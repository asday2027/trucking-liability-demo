"""A minimal A2A-style message bus. In production each agent is a separate service found through
its Agent Card; here they run in one process, but every message still passes through this log."""
import json
from dataclasses import dataclass, field
from datetime import datetime

from config import CARDS_DIR


def load_cards():
    return {p.stem: json.loads(p.read_text()) for p in sorted(CARDS_DIR.glob("*.json"))}


@dataclass
class Message:
    sender: str
    recipient: str
    kind: str
    text: str
    data: dict = field(default_factory=dict)
    time: str = field(default_factory=lambda: datetime.now().strftime("%H:%M:%S"))


class Bus:
    def __init__(self):
        self.messages = []

    def send(self, sender, recipient, kind, text, data=None):
        msg = Message(sender, recipient, kind, text, data or {})
        self.messages.append(msg)
        return msg
