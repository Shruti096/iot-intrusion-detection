"""
IoT Intrusion Detection - Live Traffic Analyzer (Streamlit UI)

 streamlit run streamlit_app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import ollama
import json

st.set_page_config(page_title="IoT-IDS Live Traffic Analyzer", layout="wide")


# ---------------------------------------------------------------------------
# Model loading (cached so it only runs once per session)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_models():
    stage1 = joblib.load('saved/stage1_reduced47_model.pkl')
    stage2 = joblib.load('saved/stage2_v2_model.pkl')
    le = joblib.load('saved/label_encoder.pkl')
    explainer = shap.TreeExplainer(stage2)
    with open('saved/feature_ranges_v2.json', 'r') as f:
        feature_ranges = json.load(f)
    return stage1, stage2, le, explainer, feature_ranges


stage1_model, stage2_model, le, explainer, feature_ranges = load_models()


# ---------------------------------------------------------------------------
# Feature conversion: nfstream raw output -> RT-IoT2022-style features
# (unchanged core logic from the notebook version validated on the FIN scan /
# SYN scan tests, plus a raw dst_port passthrough added after the ARP_poisioning
# investigation found it to be a genuinely informative, tool-agnostic signal)
# ---------------------------------------------------------------------------
def convert_nfstream_to_model_features(df):
    out = pd.DataFrame()
    eps = 1e-6

    out['flow_duration'] = df['bidirectional_duration_ms']
    out['fwd_pkts_tot'] = df['src2dst_packets']
    out['bwd_pkts_tot'] = df['dst2src_packets']

    out['fwd_pkts_per_sec'] = df['src2dst_packets'] / (df['src2dst_duration_ms'] / 1000 + eps)
    out['bwd_pkts_per_sec'] = df['dst2src_packets'] / (df['dst2src_duration_ms'] / 1000 + eps)
    out['flow_pkts_per_sec'] = df['bidirectional_packets'] / (df['bidirectional_duration_ms'] / 1000 + eps)
    out['down_up_ratio'] = df['dst2src_packets'] / (df['src2dst_packets'] + eps)

    out['flow_FIN_flag_count'] = df['bidirectional_fin_packets']
    out['flow_SYN_flag_count'] = df['bidirectional_syn_packets']
    out['flow_RST_flag_count'] = df['bidirectional_rst_packets']
    out['fwd_PSH_flag_count'] = df['src2dst_psh_packets']
    out['flow_ACK_flag_count'] = df['bidirectional_ack_packets']
    out['fwd_URG_flag_count'] = df['src2dst_urg_packets']

    out['fwd_pkts_payload.min'] = df['src2dst_min_ps']
    out['fwd_pkts_payload.max'] = df['src2dst_max_ps']
    out['fwd_pkts_payload.tot'] = df['src2dst_bytes']
    out['fwd_pkts_payload.avg'] = df['src2dst_mean_ps']
    out['fwd_pkts_payload.std'] = df['src2dst_stddev_ps']
    out['bwd_pkts_payload.min'] = df['dst2src_min_ps']
    out['bwd_pkts_payload.max'] = df['dst2src_max_ps']
    out['bwd_pkts_payload.tot'] = df['dst2src_bytes']
    out['bwd_pkts_payload.avg'] = df['dst2src_mean_ps']
    out['bwd_pkts_payload.std'] = df['dst2src_stddev_ps']
    out['flow_pkts_payload.min'] = df['bidirectional_min_ps']
    out['flow_pkts_payload.max'] = df['bidirectional_max_ps']
    out['flow_pkts_payload.tot'] = df['bidirectional_bytes']
    out['flow_pkts_payload.avg'] = df['bidirectional_mean_ps']
    out['flow_pkts_payload.std'] = df['bidirectional_stddev_ps']

    out['fwd_iat.min'] = df['src2dst_min_piat_ms']
    out['fwd_iat.max'] = df['src2dst_max_piat_ms']
    out['fwd_iat.tot'] = df['src2dst_duration_ms']
    out['fwd_iat.avg'] = df['src2dst_mean_piat_ms']
    out['fwd_iat.std'] = df['src2dst_stddev_piat_ms']
    out['bwd_iat.min'] = df['dst2src_min_piat_ms']
    out['bwd_iat.max'] = df['dst2src_max_piat_ms']
    out['bwd_iat.tot'] = df['dst2src_duration_ms']
    out['bwd_iat.avg'] = df['dst2src_mean_piat_ms']
    out['bwd_iat.std'] = df['dst2src_stddev_piat_ms']
    out['flow_iat.min'] = df['bidirectional_min_piat_ms']
    out['flow_iat.max'] = df['bidirectional_max_piat_ms']
    out['flow_iat.tot'] = df['bidirectional_duration_ms']
    out['flow_iat.avg'] = df['bidirectional_mean_piat_ms']
    out['flow_iat.std'] = df['bidirectional_stddev_piat_ms']

    out['payload_bytes_per_second'] = df['bidirectional_bytes'] / (df['bidirectional_duration_ms'] / 1000 + eps)

    out['proto_udp'] = (df['protocol'] == 17).astype(int)
    out['service_dns'] = (df['application_name'].str.contains('DNS', case=False, na=False)).astype(int)
    out['service_-'] = (df['application_is_guessed'] == 0).astype(int)

    # dst_port is a raw packet-header field nfstream already provides directly —
    # no derivation needed, and it aligns identically with Zeek's id.resp_p.
    # Added after the ARP_poisioning investigation found service_dns was a
    # training-data artifact; dst_port is a genuinely portable, tool-agnostic signal.
    out['dst_port'] = df['dst_port']

    return out


# ---------------------------------------------------------------------------
# SHAP explanation extraction (same as notebook)
# ---------------------------------------------------------------------------
def get_shap_explanation(sample_position, predicted_class_idx, X_data, shap_values_array, class_names, top_n=5):
    sample_shap = shap_values_array[sample_position, :, predicted_class_idx]
    contributions = pd.Series(sample_shap, index=X_data.columns)
    top_features = contributions.abs().sort_values(ascending=False).head(top_n)

    explanation = {
        "predicted_attack": class_names[predicted_class_idx],
        "top_features": []
    }

    for feat in top_features.index:
        explanation["top_features"].append({
            "feature": feat,
            "value": round(float(X_data.iloc[sample_position][feat]), 4),
            "direction": "supports" if contributions[feat] > 0 else "against",
            "strength": round(float(abs(contributions[feat])), 4)
        })

    return explanation


# ---------------------------------------------------------------------------
# LLM explanation (strict, no invented claims, unit-aware feature formatting)
# ---------------------------------------------------------------------------
def format_feature_for_llm(feature_name, value, direction):
    if feature_name.startswith('service_'):
        service = feature_name.replace('service_', '')
        return f"the detected service was '{service}'" if value == 1.0 else f"the service was NOT '{service}'"
    if feature_name.startswith('proto_'):
        proto = feature_name.replace('proto_', '')
        return f"the protocol was {proto}" if value == 1.0 else f"the protocol was NOT {proto}"
    if 'flag_count' in feature_name:
        clean_name = feature_name.replace('_flag_count', '').replace('flow_', '').replace('fwd_', 'forward ').replace('bwd_', 'backward ')
        return f"{clean_name} flag count was {int(value)}" + (" (absent)" if value == 0 else "")
    if 'per_sec' in feature_name:
        return f"{feature_name.replace('_', ' ')} was {int(round(value))} (a RATE, measured per second)"
    if 'payload' in feature_name:
        return f"{feature_name.replace('_', ' ')} was {int(round(value))} bytes (a SIZE, not a rate)"
    if feature_name == 'flow_duration' or '_iat.' in feature_name:
        return f"{feature_name.replace('_', ' ').replace('.', ' ')} was {value} MILLISECONDS (not seconds)"
    if feature_name == 'dst_port':
        return f"the destination port was {int(value)}"
    return f"{feature_name} = {value}"


def explain_with_llm(shap_explanation, model='phi3'):
    attack = shap_explanation['predicted_attack']
    features_text = "\n".join([
        f"- {format_feature_for_llm(f['feature'], f['value'], f['direction'])}"
        for f in shap_explanation['top_features']
    ])

    prompt = f"""A network intrusion detection model flagged this traffic as: {attack}

Observed traffic characteristics (most important first):
{features_text}

Write ONE short, factual sentence summarizing these observations. Do not add security interpretation, do not claim anything is "typical" or "suspicious" beyond what's listed, do not invent details."""

    response = ollama.generate(
        model=model,
        prompt=prompt,
        options={
            'num_predict': 80,        # hard cap on output length — prevents runaway generation
            'temperature': 0.2,       # lower temperature = more focused, less likely to wander
            'stop': ['\n\n', 'Scenario:', 'Report:', '###', '**']  # stop if it tries to start a new section
        }
    )
    text = response['response'].strip()

    # Safety net: if it still rambled past a reasonable length, keep only the first sentence.
    if len(text) > 300:
        first_period = text.find('. ')
        if first_period != -1:
            text = text[:first_period + 1]
        else:
            text = text[:300] + '...'

    return text


# ---------------------------------------------------------------------------
# Reliability checks: drift/OOD detection + confidence flagging
# ---------------------------------------------------------------------------
def check_drift(row, feature_ranges, z_threshold=3):
    """Returns the list of features whose value is more than z_threshold
    standard deviations from the training mean — i.e. features that look
    unusual compared to what the model was actually trained on."""
    out_of_range = []
    for feat, stats in feature_ranges.items():
        if feat not in row:
            continue
        value = row[feat]
        z = abs(value - stats['mean']) / (stats['std'] + 1e-6)
        if z > z_threshold:
            out_of_range.append(feat)
    return out_of_range


def get_confidence_flags(proba, top_prob_threshold=0.5, margin_threshold=0.15):
    """Given predict_proba output, flags predictions where the model itself
    isn't confident: either the top class probability is low, or it's too
    close to the second-best guess to trust as a clean call.
    Returns (top_prob, margin, is_confident) per row."""
    sorted_proba = np.sort(proba, axis=1)
    top_prob = sorted_proba[:, -1]
    second_prob = sorted_proba[:, -2]
    margin = top_prob - second_prob
    is_confident = (top_prob >= top_prob_threshold) & (margin >= margin_threshold)
    return top_prob, margin, is_confident


def get_verdict(is_confident, is_ood):
    """Combines the two independent reliability signals into one clear
    recommendation. Confidence asks 'how sure is the model, given what it
    saw'; OOD asks 'does this resemble anything it was trained on at all'.
    Either signal firing is reason enough to recommend review — they catch
    different failure modes, so treating them as a single check would miss
    the exact case (confidently wrong on unfamiliar traffic) this project
    found in testing."""
    reasons = []
    if not is_confident:
        reasons.append("low confidence")
    if is_ood:
        reasons.append("unusual traffic")
    if reasons:
        return "🔍 Review — " + " & ".join(reasons)
    return "✅ Trust"


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
st.title("IoT Intrusion Detection — Live Traffic Analyzer")
st.caption("Upload an nfstream flow capture CSV to run it through the full detection pipeline.")

uploaded_file = st.file_uploader("Upload nfstream capture CSV", type="csv")

if uploaded_file is not None:
    raw_df = pd.read_csv(uploaded_file)
    st.success(f"Loaded {len(raw_df)} flows.")

    with st.spinner("Converting features..."):
        X = convert_nfstream_to_model_features(raw_df)

    with st.spinner("Running Stage 1 (attack detection)..."):
        # Stage 1 was not retrained and doesn't use dst_port — pass only its expected columns
        stage1_preds = stage1_model.predict(X[list(stage1_model.feature_names_in_)])

    n_attack = int((stage1_preds == 1).sum())
    n_normal = int((stage1_preds == 0).sum())

    col1, col2, col3 = st.columns(3)
    col1.metric("Total flows", len(X))
    col2.metric("Flagged as attack", n_attack)
    col3.metric("Normal", n_normal)

    if n_attack == 0:
        st.info("No attack traffic detected in this capture.")
    else:
        attack_mask = stage1_preds == 1
        X_attack = X[attack_mask].reset_index(drop=True)
        raw_attack = raw_df[attack_mask].reset_index(drop=True)

        # Stage 2 (v2) uses 46 original features (service_dns removed) plus dst_port,
        # a raw protocol-level field added back after finding it meaningfully helps
        # identify port-specific attacks like SSH brute force
        X_attack_s2 = X_attack.drop(columns=['service_dns'])

        with st.spinner("Running Stage 2 (attack type classification)..."):
            stage2_preds = stage2_model.predict(X_attack_s2)
            stage2_proba = stage2_model.predict_proba(X_attack_s2)
            stage2_labels = le.inverse_transform(stage2_preds)
            top_prob, margin, is_confident = get_confidence_flags(stage2_proba)

        with st.spinner("Checking for out-of-distribution traffic..."):
            drift_flags = X_attack_s2.apply(lambda row: check_drift(row, feature_ranges), axis=1)
            n_unusual_features = drift_flags.apply(len)
            # Require several features to be unusual at once, not just one —
            # a single-feature threshold fired on nearly every live-captured
            # flow (even correct predictions), since nfstream's engineered
            # features sit on a slightly different scale than RT-IoT2022's
            # original Zeek-computed ones. Requiring multiple simultaneous
            # outliers makes this a meaningful signal instead of near-universal noise.
            OOD_MIN_UNUSUAL_FEATURES = 3
            is_ood = n_unusual_features >= OOD_MIN_UNUSUAL_FEATURES

        verdict = [get_verdict(c, o) for c, o in zip(is_confident, is_ood)]

        id_cols = [c for c in ['src_ip', 'dst_ip', 'src_port', 'dst_port'] if c in raw_attack.columns]
        results = raw_attack[id_cols].copy() if id_cols else pd.DataFrame(index=X_attack_s2.index)
        results['predicted_attack_type'] = stage2_labels
        results['verdict'] = verdict
        results['confidence'] = (top_prob * 100).round(1)
        results['unusual_features_count'] = n_unusual_features

        st.subheader("Detected Attack Flows")
        st.dataframe(results)

        st.subheader("Attack Type Distribution")
        st.bar_chart(results['predicted_attack_type'].value_counts())

        n_review = int(sum(1 for v in verdict if v != "✅ Trust"))
        if n_review > 0:
            st.warning(f"{n_review} of {len(X_attack_s2)} flows ({n_review/len(X_attack_s2)*100:.1f}%) are flagged for review — either the model wasn't confident, the traffic looked statistically unusual compared to training data, or both. Treat these labels as candidates for analyst review rather than confirmed calls.")
        else:
            st.success("All flows passed both reliability checks — confident predictions on traffic that resembles the training data.")

        st.subheader("Accuracy vs. Known Ground Truth (optional)")
        st.caption("If you know the true attack type for this capture (e.g. you ran this attack yourself), enter it below to compare accuracy on in-distribution vs. out-of-distribution flows.")
        ground_truth_label = st.selectbox("This capture's actual attack type:", options=['(not specified)'] + list(le.classes_))

        if ground_truth_label != '(not specified)':
            correct = (results['predicted_attack_type'] == ground_truth_label)

            in_dist_mask = ~is_ood
            ood_mask = is_ood

            col_a, col_b = st.columns(2)
            with col_a:
                if in_dist_mask.sum() > 0:
                    acc_in_dist = correct[in_dist_mask].mean()
                    st.metric("Accuracy — in-distribution flows", f"{acc_in_dist*100:.1f}%", help=f"n={int(in_dist_mask.sum())}")
                else:
                    st.metric("Accuracy — in-distribution flows", "N/A (0 flows)")
            with col_b:
                if ood_mask.sum() > 0:
                    acc_ood = correct[ood_mask].mean()
                    st.metric("Accuracy — flagged OOD flows", f"{acc_ood*100:.1f}%", help=f"n={int(ood_mask.sum())}")
                else:
                    st.metric("Accuracy — flagged OOD flows", "N/A (0 flows)")

        # Cache SHAP values for this file/session so re-selecting flows doesn't recompute
        cache_key = f"shap_{uploaded_file.name}_{len(X_attack_s2)}"
        if cache_key not in st.session_state:
            with st.spinner("Computing SHAP values for this capture..."):
                st.session_state[cache_key] = explainer.shap_values(X_attack_s2)
        shap_values = st.session_state[cache_key]

        st.subheader("Inspect a Flow")
        selected_idx = st.selectbox(
            "Select a flow to explain",
            options=list(range(len(X_attack_s2))),
            format_func=lambda i: f"Flow {i}: {stage2_labels[i]} ({verdict[i]})"
        )

        if st.button("Explain this flow"):
            predicted_class_idx = int(stage2_preds[selected_idx])

            explanation = get_shap_explanation(
                selected_idx, predicted_class_idx, X_attack_s2, shap_values, le.classes_
            )

            st.write(f"**Predicted attack type:** {explanation['predicted_attack']}")
            st.write(f"**Verdict:** {verdict[selected_idx]}")
            st.write("**Top contributing features:**")
            for f in explanation['top_features']:
                st.write(f"- {f['feature']}: value={f['value']} ({f['direction']} this prediction, strength={f['strength']})")

            with st.spinner("Generating analyst explanation (phi3 via Ollama)..."):
                try:
                    llm_text = explain_with_llm(explanation)
                    st.success(llm_text)
                except Exception as e:
                    st.error(f"LLM explanation failed — is Ollama running with phi3 pulled? ({e})")