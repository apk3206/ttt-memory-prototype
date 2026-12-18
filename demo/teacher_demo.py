"""Teacher presentation and live inference for the trained Stage 2 models."""
import json
from pathlib import Path
import sys

import pandas as pd
import streamlit as st
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from demo.teacher_inference import generate, load_teacher_model, load_tokenizer

st.set_page_config(page_title='TTT Memory Lab', layout='wide')
torch.set_num_threads(2)


@st.cache_resource(max_entries=6)
def get_model(kind, seed, device):
    return load_teacher_model(kind, seed, device)


@st.cache_resource
def get_tokenizer():
    return load_tokenizer()


@st.cache_data
def get_history():
    rows = []
    for folder in (ROOT / 'experiments/stage2').glob('*_s*'):
        if not folder.is_dir():
            continue
        kind, seed = folder.name.split('_s')
        for line in (folder / 'metrics.jsonl').read_text(encoding='utf-8').splitlines():
            rows.append({'model': 'Attention' if kind == 'attn' else 'TTT',
                         'seed': int(seed), **json.loads(line)})
    return pd.DataFrame(rows)


st.title('TTT Memory Lab')
st.caption('Language modeling research · Stage 2 results and live generation')
history = get_history()
final = history[history['step'] == 1000]
summary = final.groupby('model')['val_loss'].mean()
cols = st.columns(3)
cols[0].metric('Attention mean NLL', f"{summary['Attention']:.4f}")
cols[1].metric('TTT mean NLL', f"{summary['TTT']:.4f}")
cols[2].metric('TTT minus attention', f"{summary['TTT'] - summary['Attention']:+.4f}")
st.caption('Three seeds · 4.096 million target tokens per run · lower NLL is better')

results, live, plan = st.tabs(['Experiment results', 'Live generation', 'Next research tasks'])
with results:
    st.subheader('Validation loss during training')
    seed = st.selectbox('Run seed', [42, 123, 2026])
    subset = history[history['seed'] == seed]
    chart = subset.pivot(index='step', columns='model', values='val_loss')
    st.line_chart(chart)
    st.subheader('Final results across seeds')
    st.dataframe(final[['model', 'seed', 'val_loss', 'val_ppl', 'elapsed_seconds', 'params']], hide_index=True)
    st.caption('Elapsed time includes evaluation and checkpoint overhead. Results use a fixed validation sample.')

with live:
    st.subheader('Generate a story with trained checkpoints')
    device_options = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])
    with st.form('generation'):
        prompt = st.text_area('Story prompt', 'Once upon a time, there was a little girl named')
        c1, c2, c3 = st.columns(3)
        run_seed = c1.selectbox('Checkpoint seed', [42, 123, 2026])
        device = c2.selectbox('Device', device_options, index=len(device_options) - 1)
        length = c3.slider('New tokens', 8, 48, 16)
        temperature = st.slider('Temperature (0 = greedy)', 0.0, 1.5, 0.8, 0.1)
        submitted = st.form_submit_button('Generate with both models')
    if submitted:
        try:
            tokenizer = get_tokenizer()
            for column, kind, title in zip(st.columns(2), ['attn', 'ttt'], ['Attention', 'TTT-Linear']):
                with column:
                    st.subheader(title)
                    with st.spinner('Loading checkpoint and generating…'):
                        model = get_model(kind, run_seed, device)
                        text, top, seconds, truncated = generate(model, tokenizer, prompt, length,
                                                                  temperature, run_seed, device)
                    st.write(prompt)
                    st.success(text or '(No visible text generated)')
                    st.caption(f'{length} tokens in {seconds:.2f} s · {device}')
                    if truncated:
                        st.info('The prompt was shortened to fit the 256 token context.')
                    st.write('Next token probabilities')
                    st.dataframe(pd.DataFrame(top, columns=['Token', 'Probability']), hide_index=True)
        except (ValueError, FileNotFoundError, RuntimeError) as exc:
            st.error(str(exc))
    st.caption('Each step recomputes the available prefix. These small models are trained on TinyStories.')

with plan:
    st.subheader('Stage 3 research tasks')
    st.markdown('''
1. Re-evaluate saved checkpoints on the same validation windows and record the differences.
2. Fix streaming across partial mini-batches and verify generation matches full-prefix inference.
3. Build a delayed recall task with random key and value pairs, then train and evaluate both models on it.
4. Compare causal write gates and forgetting with matched training budgets.
5. Evaluate on a separate document level test split and report results across seeds.
''')
    st.caption('See docs/research/STAGE2_REVIEW_AND_DEMO.md for the presentation sequence and limitations.')
