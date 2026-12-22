"""Private document libraries for the hosted app: one per visitor, kept in memory only.

On your own computer one saved library is right: you're the only user. On a hosted app, a shared library would let
every visitor see, search and delete everyone's uploads. So each visitor gets their own, under a random name that only
their session knows. Streamlit doesn't tell the app when a visitor leaves, so libraries that haven't been used for a
while are deleted instead, which also frees the server's memory.
"""

import threading
import time
import uuid

import config
from assistant.vector_store import VectorStore


class PrivateLibraries:
    def __init__(self):
        self._lock = threading.Lock()     # several visitors can use the app at the same moment
        self._libraries: dict[str, list] = {}   # name -> [VectorStore, last used]

    def get(self, name: str | None) -> tuple[str, VectorStore, bool]:
        """The library with this name, or a new one. Returns (name, library, expired): expired is True when the
        name was given but its library had been deleted for being unused. Also deletes other unused libraries."""
        now = time.time()
        with self._lock:
            expired = bool(name) and name not in self._libraries
            if expired or not name:
                name = f"visitor-{uuid.uuid4().hex[:20]}"
                self._libraries[name] = [VectorStore(collection_name=name, in_memory=True), now]
            self._libraries[name][1] = now
            for other, (library, used) in list(self._libraries.items()):
                if now - used > config.PRIVATE_IDLE_MINUTES * 60:
                    library.drop()
                    del self._libraries[other]
            return name, self._libraries[name][0], expired

    def __contains__(self, name: str) -> bool:
        return name in self._libraries

    def make_idle(self, name: str) -> None:
        """For tests: pretend this library hasn't been used for longer than the limit."""
        self._libraries[name][1] -= config.PRIVATE_IDLE_MINUTES * 60 + 1


# One for the whole app, shared by every visitor's session (it holds their libraries, it doesn't show them).
LIBRARIES = PrivateLibraries()
