import argparse
import json
import os
import sys
import time
import streamlit as st
from narel_vision.refinement import hitl

def arguments():
    ap = argparse.ArgumentParser()
    ap.add_argument('--map', dest='map_data', default='results/maps/map_B.json')
    ap.add_argument('--output', default='results/maps')
    ap.add_argument('--live', type=float, metavar='SECONDS', help='Moving wheelchair: reload map every SECONDS and queue actions rather than applying them')
    ap.add_argument('--actions', default=None, help='Action queue (default OUTPUT/actions.jsonl)')
    a = ap.parse_known_args()[0]
    a.actions = a.actions or os.path.join(a.output, 'actions.jsonl')
    return a

def floor_plan(doc):
    previous_mapper = os.environ.get('MAPPER_PATH', 'robot-map-builder-main')
    sys.path.insert(0, previous_mapper)
    try:
        from models.semantic_models import SemanticMap
        from services.map_visualizer import generate_floor_plan
    except ImportError:
        return None
    fig = generate_floor_plan(SemanticMap.model_validate(doc['map_data']), figsize=(7, 6))
    if doc['pending']:
        fig.axes[0].scatter([p['x'] for p in doc['pending'].values()], [p['y'] for p in doc['pending'].values()], marker='*', s=200, color='orange', zorder=5, label='Pending')
    return fig

def apply_action(action, *args, **kwargs):
    if ARGS.live:
        hitl.enqueue_action(ARGS.actions, action, *args, **kwargs)
        st.toast('Action submitted')
        st.rerun()
    try:
        st.session_state.versions.append(action(st.session_state.versions[-1], *args, **kwargs))
    except (KeyError, ValueError, StopIteration) as e:
        st.error(str(e))
        return
    st.rerun()

def review_card(r, doc):
    obj, reason = (r['object'], r['reason'])
    k = f'{obj}|{reason}'
    with st.expander(f"{obj} - {reason}: {r['detail']}"):
        if reason == 'new_object':
            rooms = [h['name'] for h in doc['map_data']['rooms']]
            p = doc['pending'][obj]
            room_name = st.selectbox('Room', rooms, key=f'room_{k}', index=rooms.index(p['room']) if p['room'] in rooms else 0)
            if st.button('Add to map', key=f'a_{k}'):
                apply_action(hitl.accept_new, obj, room_name)
            if st.button('Reject', key=f'd_{k}'):
                apply_action(hitl.reject_new, obj)
        elif reason == 'uncertain_label':
            new_value = st.text_input('Correct class', key=f'c_{k}')
            if st.button('Keep map class', key=f'm_{k}'):
                apply_action(hitl.confirm, obj)
            if st.button('Change class', key=f'e_{k}') and new_value:
                apply_action(hitl.change_label, obj, new_value)
        elif reason == 'dimension_mismatch':
            if st.button('Apply observed dimensions', key=f'o_{k}'):
                apply_action(hitl.apply_measurements, obj)
            if st.button('Keep', key=f'k_{k}'):
                apply_action(hitl.confirm, obj)
        else:
            if st.button('Keep', key=f'k_{k}'):
                apply_action(hitl.confirm, obj)
            if st.button('Delete', key=f'x_{k}'):
                apply_action(hitl.delete_object, obj)

def main():
    st.set_page_config(page_title='NAREL-Vision: review', layout='wide')
    args = ARGS
    if args.live:
        try:
            with open(args.map_data, encoding='utf-8') as f:
                doc = json.load(f)
        except (OSError, json.JSONDecodeError):
            time.sleep(0.5)
            st.rerun()
    else:
        if 'versions' not in st.session_state:
            with open(args.map_data, encoding='utf-8') as f:
                st.session_state.versions = [json.load(f)]
        doc = st.session_state.versions[-1]
    st.title('Refined map review')
    with st.sidebar:
        st.write(doc['summary'])
        st.write(doc['navigability'])
        if not args.live and st.button('Undo', disabled=len(st.session_state.versions) < 2):
            st.session_state.versions.pop()
            st.rerun()
        if st.button('Save C'):
            os.makedirs(args.output, exist_ok=True)
            for name, content in (('map_C.json', doc), ('map_C_compatible.json', doc['map_data'])):
                with open(os.path.join(args.output, name), 'w', encoding='utf-8') as f:
                    json.dump(content, f, ensure_ascii=False, indent=2)
            st.success(f'Saved to {args.output}/')
    left, right = st.columns([3, 2])
    with left:
        fig = floor_plan(doc)
        if fig is not None:
            st.pyplot(fig)
        else:
            st.info('Mapper visualizer unavailable.')
    with right:
        st.subheader(f"Review queue ({len(doc['review_queue'])})")
        for r in doc['review_queue']:
            review_card(r, doc)
        st.subheader('Add an object')
        rooms = [h['name'] for h in doc['map_data']['rooms']]
        with st.form('add_object'):
            object_class = st.text_input('Class')
            x = st.number_input('x (m)', value=0.0)
            y = st.number_input('y (m)', value=0.0)
            width = st.number_input('Width (m)', value=0.5, min_value=0.05)
            height = st.number_input('Length (m)', value=0.5, min_value=0.05)
            room_name = st.selectbox('Room', rooms)
            if st.form_submit_button('Add') and object_class:
                apply_action(hitl.add_object, object_class, x, y, width, height, room_name)
        st.subheader('Action log')
        st.dataframe(doc['action_log'])
    if args.live:
        time.sleep(args.live)
        st.rerun()
ARGS = arguments()
main()
