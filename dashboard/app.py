
import os
from io import StringIO

import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv(
    "PREDICTGUARD_API_URL",
    "http://127.0.0.1:8000",
).rstrip("/")

REQUIRED_COLUMNS = [
    "machine_id",
    "type",
    "air_temperature",
    "process_temperature",
    "rotational_speed",
    "torque",
    "tool_wear",
]

st.set_page_config(
    page_title="PredictGuard AI",
    page_icon="🏭",
    layout="wide",
)

st.title("🏭 PredictGuard AI")
st.caption(
    "Predictive Maintenance Platform | "
    "AutoGluon + FastAPI + Streamlit"
)


def api_request(method, path, payload=None):
    try:
        response = requests.request(
            method,
            f"{API_URL}{path}",
            json=payload,
            timeout=30,
        )
        response.raise_for_status()
        return response.json()

    except requests.exceptions.ConnectionError:
        st.error(
            "Cannot connect to FastAPI. "
            "Start the backend on port 8000."
        )

    except requests.exceptions.Timeout:
        st.error("API request timed out.")

    except requests.exceptions.HTTPError as exc:
        st.error(
            f"API error: {exc.response.status_code}"
        )
        if exc.response.status_code == 422:
            st.json(exc.response.json())

    except (ValueError, requests.RequestException) as exc:
        st.error(f"Unexpected API response: {exc}")

    return None


# --------------------------------------------------
# Sidebar: API status
# --------------------------------------------------
with st.sidebar:
    st.header("System Status")

    health = api_request("GET", "/ready")

    if health:
        st.success("API connected")
        st.write(
            "Model version:",
            health.get("model_version", "Unknown"),
        )
        st.write(
            "Model:",
            health.get("model", "Unknown"),
        )
    else:
        st.warning("Backend unavailable")

    st.divider()
    st.info(
        "Prototype trained on the synthetic "
        "AI4I 2020 dataset. Predictions are "
        "not validated for industrial use."
    )


# --------------------------------------------------
# Dashboard tabs
# --------------------------------------------------
single_tab, batch_tab, about_tab = st.tabs(
    [
        "Single Machine Prediction",
        "Batch Predictions",
        "About the Model",
    ]
)


# --------------------------------------------------
# Tab 1: Single machine prediction
# --------------------------------------------------
with single_tab:
    st.subheader("Machine Risk Assessment")

    with st.form("machine_form"):
        machine_id = st.text_input(
            "Machine ID",
            value="CNC-104",
        )

        machine_type = st.selectbox(
            "Product Type",
            ["L", "M", "H"],
        )

        left, right = st.columns(2)

        with left:
            air_temp = st.number_input(
                "Air Temperature (K)",
                min_value=200.0,
                max_value=500.0,
                value=298.1,
            )

            process_temp = st.number_input(
                "Process Temperature (K)",
                min_value=200.0,
                max_value=500.0,
                value=308.6,
            )

            rotational_speed = st.number_input(
                "Rotational Speed (RPM)",
                min_value=1.0,
                max_value=10000.0,
                value=1350.0,
            )

        with right:
            torque = st.number_input(
                "Torque (Nm)",
                min_value=0.0,
                max_value=1000.0,
                value=52.0,
            )

            tool_wear = st.number_input(
                "Tool Wear (min)",
                min_value=0.0,
                max_value=100000.0,
                value=210.0,
            )

        submitted = st.form_submit_button(
            "Predict Machine Risk",
            type="primary",
        )

    if submitted:
        payload = {
            "machine_id": machine_id,
            "type": machine_type,
            "air_temperature": air_temp,
            "process_temperature": process_temp,
            "rotational_speed": rotational_speed,
            "torque": torque,
            "tool_wear": tool_wear,
        }

        result = api_request(
            "POST", "/predict", payload
        )

        if result:
            st.session_state["last_prediction"] = result
        else:
            st.session_state.pop("last_prediction", None)

    result = st.session_state.get("last_prediction")

    if result:
        probability = result["failure_probability"]

        st.divider()
        st.subheader("Prediction Results")

        a, b, c = st.columns(3)

        a.metric(
            "Failure Probability",
            f"{probability:.2%}",
        )
        b.metric(
            "Risk Level",
            result["risk_level"],
        )
        c.metric(
            "Decision Threshold",
            f"{result['decision_threshold']:.0%}",
        )

        st.progress(
            max(0.0, min(1.0, probability))
        )

        if result["predicted_failure"]:
            st.error(
                "Potential machine failure flagged "
                "by the model."
            )
        else:
            st.success(
                "No failure flagged at the "
                "configured threshold."
            )

        st.caption(
            "Model output is a prototype estimate, "
            "not an operational safety guarantee."
        )

        with st.expander("Raw API Response"):
            st.json(result)


# --------------------------------------------------
# Tab 2: Batch prediction
# --------------------------------------------------
with batch_tab:
    st.subheader("Batch Machine Analysis")

    template = pd.DataFrame([
        {
            "machine_id": "CNC-101",
            "type": "L",
            "air_temperature": 298.1,
            "process_temperature": 308.6,
            "rotational_speed": 1350,
            "torque": 52,
            "tool_wear": 210,
        },
        {
            "machine_id": "CNC-102",
            "type": "M",
            "air_temperature": 300.1,
            "process_temperature": 310.2,
            "rotational_speed": 1500,
            "torque": 35,
            "tool_wear": 80,
        },
    ])

    st.download_button(
        "Download Sample CSV",
        data=template.to_csv(index=False),
        file_name="machines_sample.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader(
        "Upload machine sensor CSV",
        type=["csv"],
    )

    if uploaded is not None:
        try:
            data = pd.read_csv(uploaded)

            if data.empty:
                st.error("The uploaded CSV is empty.")
                st.stop()

            missing = [
                c for c in REQUIRED_COLUMNS
                if c not in data.columns
            ]

            if missing:
                st.error(
                    f"Missing columns: {missing}"
                )
            else:
                st.write("Uploaded records:", len(data))
                st.dataframe(
                    data.head(10),
                    hide_index=True,
                )

                if st.button(
                    "Run Batch Predictions",
                    type="primary",
                ):
                    all_predictions = []
                    successful = True

                    with st.spinner(
                        "Running model inference..."
                    ):
                        # API maximum is 100 machines per call.
                        for start in range(0, len(data), 100):
                            chunk = data.iloc[
                                start:start + 100
                            ]

                            # Convert NumPy scalar values
                            # into JSON-compatible Python types.
                            records = (
                                chunk.astype(object)
                                .where(pd.notna(chunk), None)
                                .to_dict(orient="records")
                            )

                            payload = {"machines": records}

                            response = api_request(
                                "POST",
                                "/predict/batch",
                                payload,
                            )

                            if response is None:
                                successful = False
                                break

                            all_predictions.extend(
                                response["predictions"]
                            )

                    if successful:
                        st.session_state[
                            "batch_results"
                        ] = pd.DataFrame(all_predictions)
                    else:
                        st.session_state.pop(
                            "batch_results", None
                        )

        except (pd.errors.ParserError, UnicodeError) as exc:
            st.error(f"Invalid CSV: {exc}")

    if "batch_results" in st.session_state:
        results = st.session_state["batch_results"]

        st.divider()
        st.subheader("Batch Results")

        a, b, c = st.columns(3)

        a.metric("Machines Analyzed", len(results))
        b.metric(
            "Failure Alerts",
            int(results["predicted_failure"].sum()),
        )
        c.metric(
            "Average Model Score",
            f"{results['failure_probability'].mean():.2%}",
        )

        st.dataframe(
            results.sort_values(
                "failure_probability",
                ascending=False,
            ),
            hide_index=True,
            use_container_width=True,
        )

        chart_data = (
            results[
                ["machine_id", "failure_probability"]
            ]
            .set_index("machine_id")
        )

        st.bar_chart(chart_data)

        st.download_button(
            "Download Prediction Results",
            data=results.to_csv(index=False),
            file_name="predictguard_results.csv",
            mime="text/csv",
        )


# --------------------------------------------------
# Tab 3: Model information
# --------------------------------------------------
with about_tab:
    st.subheader("Model Information")

    st.write("**Algorithm:** Tuned LightGBM")
    st.write("**Framework:** AutoGluon")
    st.write("**Primary metric:** Average precision")
    st.write("**Dataset:** AI4I 2020 Predictive Maintenance")

    st.markdown(
        """
        ### Model limitations

        - Synthetic training dataset
        - No real-world equipment validation
        - Failure classification, not remaining useful life
        - Scores are not guaranteed to be calibrated probabilities
        - Risk categories are demonstration rules

        ### Technical architecture

        Streamlit → FastAPI → Pydantic →
        Feature Engineering → AutoGluon → JSON
        """
    )
