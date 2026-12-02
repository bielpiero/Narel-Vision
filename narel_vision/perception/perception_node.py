import json
import os
import time
from collections import deque
import cv2
import message_filters
import numpy as np
import rclpy
import tf2_ros
import yaml
from cv_bridge import CvBridge, CvBridgeError
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from narel_vision.perception import geometry
from narel_vision.perception.tracking import Tracker

def qos(reliable: bool, depth: int=5) -> QoSProfile:
    policy = QoSReliabilityPolicy.RELIABLE if reliable else QoSReliabilityPolicy.BEST_EFFORT
    return QoSProfile(reliability=policy, depth=depth, history=QoSHistoryPolicy.KEEP_LAST)

class PerceptionNode(Node):

    def __init__(self):
        super().__init__('perception')
        self.declare_parameter('config', 'config/config.yaml')
        with open(self.get_parameter('config').value, encoding='utf-8') as f:
            self.p = yaml.safe_load(f)['perception']
        from ultralytics import YOLO
        self.model = YOLO(self.p['weights'])
        by_name = {n: i for i, n in self.model.names.items()}
        self.ids = [by_name[c] for c in self.p['classes'] if c in by_name]
        self.tracking = Tracker(self.p['association_distance'], self.p['window'], relative_gate=self.p['relative_gate'])
        self.with_trajectory = self.p['target_frame'] != self.p['wheelchair_frame']
        self.trajectory = deque(maxlen=self.p['max_poses'])
        self.bridge = CvBridge()
        self.K = None
        self.size = None
        self.pair_count = self.processed_count = 0
        self.t_proc = 0.0
        new_object = not os.path.exists('latencies.csv')
        self.lat_csv = open('latencies.csv', 'a', encoding='utf-8', buffering=1)
        if new_object:
            self.lat_csv.write('capture_time_s,processing_time_ms,total_time_ms,n_detections\n')
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self, spin_thread=True)
        self.create_subscription(CameraInfo, self.p['camera_info_topic'], self.on_camera_info, qos(False))
        rgb = message_filters.Subscriber(self, Image, self.p['rgb_topic'], qos_profile=qos(False))
        depth_data = message_filters.Subscriber(self, Image, self.p['depth_topic'], qos_profile=qos(False))
        self.sync = message_filters.ApproximateTimeSynchronizer([rgb, depth_data], queue_size=10, slop=self.p['slop'])
        self.sync.registerCallback(self.on_image_pair)
        self.object_publisher = self.create_publisher(String, self.p['objects_topic'], qos(True, 10))
        self.image_publisher = None
        if self.p['publish_image']:
            self.image_publisher = self.create_publisher(Image, self.p['image_topic'], qos(True, 2))
        self.create_timer(self.p['save_period'], self.save)
        self.create_timer(5.0, self.report)
        self.get_logger().info('Perception node started')

    def on_camera_info(self, msg):
        self.K = (msg.k[0], msg.k[4], msg.k[2], msg.k[5])
        self.size = (msg.height, msg.width)

    def lookup_tf(self, stamp):
        try:
            tf = self.tf_buffer.lookup_transform(self.p['target_frame'], self.p['optical_frame'], Time.from_msg(stamp), timeout=Duration(seconds=0.05))
        except tf2_ros.TransformException as e:
            self.get_logger().warn(f'TF unavailable: {e}', throttle_duration_sec=5.0)
            return None
        return geometry.matrix_from_tf(tf.transform)

    def record_pose(self, stamp):
        try:
            tf = self.tf_buffer.lookup_transform(self.p['target_frame'], self.p['wheelchair_frame'], Time.from_msg(stamp), timeout=Duration(seconds=0.05))
        except tf2_ros.TransformException:
            return
        pose = geometry.planar_pose(*geometry.matrix_from_tf(tf.transform))
        if geometry.new_pose(self.trajectory, pose, self.p['trajectory_step_m'], self.p['trajectory_step_deg']):
            self.trajectory.append(pose)

    def on_image_pair(self, rgb_msg, depth_msg):
        self.pair_count += 1
        if self.K is None or self.pair_count % self.p['frame_stride']:
            return
        start = time.perf_counter()
        tf = self.lookup_tf(rgb_msg.header.stamp)
        if tf is None:
            return
        try:
            bgr = self.bridge.imgmsg_to_cv2(rgb_msg, 'bgr8')
            depth = self.bridge.imgmsg_to_cv2(depth_msg, 'passthrough')
        except CvBridgeError as e:
            self.get_logger().error(f'Image conversion failed: {e}')
            return
        if bgr.shape[:2] != depth.shape[:2] or bgr.shape[:2] != self.size:
            self.get_logger().warn(f'Inconsistent sizes: RGB {bgr.shape[:2]}, depth {depth.shape[:2]}, CameraInfo {self.size}', throttle_duration_sec=5.0)
            return
        if self.with_trajectory:
            self.record_pose(rgb_msg.header.stamp)
        annotated = bgr.copy() if self.image_publisher else None
        detections = self.detect(bgr, depth, *tf, annotated)
        self.tracking.update(detections)
        if annotated is not None:
            output = self.bridge.cv2_to_imgmsg(annotated, 'bgr8')
            output.header = rgb_msg.header
            self.image_publisher.publish(output)
        self.processed_count += 1
        processing_time = time.perf_counter() - start
        self.t_proc += processing_time
        capture_time = Time.from_msg(rgb_msg.header.stamp)
        t_total = (self.get_clock().now() - capture_time).nanoseconds
        self.lat_csv.write(f'{capture_time.nanoseconds * 1e-09:.3f},{processing_time * 1000.0:.1f},{t_total * 1e-06:.1f},{len(detections)}\n')

    def detect(self, bgr, depth, R, t, annotated=None):
        p = self.p
        res = self.model.predict(bgr, imgsz=p['imgsz'], conf=p['min_confidence'], classes=self.ids, retina_masks=True, verbose=False)[0]
        if res.masks is None:
            return []
        detections = []
        for m, object_class, conf in zip(res.masks.data.cpu().numpy(), res.boxes.cls.cpu().numpy(), res.boxes.conf.cpu().numpy()):
            mask = m.astype(bool)
            if mask.shape != depth.shape:
                continue
            points = geometry.points_3d(geometry.erode(mask, p['erosion_px']), depth, self.K, p['z_min'], p['z_max'], p['percentile'])
            if len(points) < p['min_points']:
                continue
            box = geometry.footprint_box(points @ R.T + t, p['percentile'], p['ground_z'])
            name = res.names[int(object_class)]
            detections.append({'object_class': name, 'confidence': float(conf), 'truncated': geometry.touches_border(mask), **box})
            if annotated is not None:
                contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(annotated, contours, -1, (0, 255, 0), 2)
                x, y = contours[0][0][0] if contours else (0, 12)
                cv2.putText(annotated, f'{name} {conf:.2f}', (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        return detections

    def save(self):
        doc = {'frame': self.p['target_frame'], 'stamp': self.get_clock().now().nanoseconds * 1e-09, 'objects': self.tracking.summary(self.p['min_publish_observations'])}
        if self.with_trajectory:
            doc['trajectory'] = [[round(v, 3) for v in pose] for pose in self.trajectory]
        text = json.dumps(doc, ensure_ascii=False, indent=1)
        path = self.p['output_file']
        with open(path + '.tmp', 'w', encoding='utf-8') as f:
            f.write(text)
        os.replace(path + '.tmp', path)
        self.object_publisher.publish(String(data=text))

    def report(self):
        average = 1000.0 * self.t_proc / self.processed_count if self.processed_count else 0.0
        self.get_logger().info(f'pairs={self.pair_count} processed={self.processed_count} t average={average:.0f} ms tracks={len(self.tracking.tracks)}')

def main(args=None):
    rclpy.init(args=args)
    node = PerceptionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
if __name__ == '__main__':
    main()
