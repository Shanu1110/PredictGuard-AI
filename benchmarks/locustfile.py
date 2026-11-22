
from locust import HttpUser, task, between


MACHINE = {
    "machine_id": "LOAD-001",
    "type": "L",
    "air_temperature": 298.1,
    "process_temperature": 308.6,
    "rotational_speed": 1350,
    "torque": 52,
    "tool_wear": 210,
}


class PredictGuardUser(HttpUser):
    wait_time = between(0.5, 1.5)

    @task(4)
    def predict_single(self):
        with self.client.post(
            "/predict",
            json=MACHINE,
            name="POST /predict",
            catch_response=True,
            timeout=20,
        ) as response:
            if response.status_code != 200:
                response.failure(
                    f"HTTP {response.status_code}"
                )
                return

            try:
                data = response.json()

                probability = data[
                    "failure_probability"
                ]

                if not 0 <= probability <= 1:
                    response.failure(
                        "Invalid probability"
                    )

            except (ValueError, KeyError, TypeError):
                response.failure(
                    "Malformed prediction response"
                )

    @task(1)
    def predict_batch(self):
        payload = {
            "machines": [
                {
                    **MACHINE,
                    "machine_id": f"LOAD-{i:03d}",
                }
                for i in range(10)
            ]
        }

        with self.client.post(
            "/predict/batch",
            json=payload,
            name="POST /predict/batch (10)",
            catch_response=True,
            timeout=20,
        ) as response:
            if response.status_code != 200:
                response.failure(
                    f"HTTP {response.status_code}"
                )
                return

            try:
                data = response.json()

                if (
                    data["total_machines"] != 10
                    or len(data["predictions"]) != 10
                ):
                    response.failure(
                        "Unexpected batch size"
                    )

            except (ValueError, KeyError, TypeError):
                response.failure(
                    "Malformed batch response"
                )
