
import json
import logging
import sys
from datetime import datetime, timezone


class JsonFormatter(logging.Formatter):
    def format(self, record):
        event = {
            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }

        for field in [
            "request_id",
            "method",
            "path",
            "status_code",
            "duration_ms",
        ]:
            if hasattr(record, field):
                event[field] = getattr(
                    record, field
                )

        if record.exc_info:
            event["exception"] = self.formatException(
                record.exc_info
            )

        return json.dumps(
            event, default=str
        )


def configure_logging(level="INFO"):
    root = logging.getLogger()
    root.setLevel(level)

    # Avoid duplicate handlers on reload.
    for handler in root.handlers[:]:
        root.removeHandler(handler)

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())

    root.addHandler(handler)
