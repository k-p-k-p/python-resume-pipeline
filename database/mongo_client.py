from __future__ import annotations

from pymongo import MongoClient
from pymongo.collection import Collection
from pymongo.database import Database


class MongoDBClient:
    def __init__(self, uri: str, db_name: str) -> None:
        self._client = MongoClient(uri)
        self._db: Database = self._client[db_name]

    def collection(self, name: str) -> Collection:
        return self._db[name]
