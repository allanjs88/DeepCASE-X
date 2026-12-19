"""Single-user local review of a completed review run."""

import json
import sqlite3
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Literal

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

RISK = {"benign": 0, "low": 1, "suspicious": 2, "malicious": 3}


class Revision(BaseModel):
    run_id: str
    revision: int


class Review(Revision):
    reviewer: str = Field(min_length=1, max_length=100)
    examples: list[int] = Field(min_length=1, max_length=100)
    decision: Literal["benign", "low", "suspicious", "malicious", "mixed", "defer"]
    note: str = Field(default="", max_length=2000)


def now():
    return datetime.now(UTC).isoformat()


def router(root, expected_experiment=None):
    routes = APIRouter()

    @contextmanager
    def session(edit=None):
        try:
            db = sqlite3.connect(
                (root / "review.sqlite").resolve().as_uri() + "?mode=rw", uri=True
            )
        except sqlite3.Error as e:
            raise HTTPException(
                503, "Set DEEPCASE_TRAINING_DIR to a completed review run"
            ) from e
        try:
            db.row_factory = sqlite3.Row
            with db:
                db.execute("BEGIN IMMEDIATE" if edit else "BEGIN")
                run = db.execute("SELECT * FROM run").fetchone()
                if not run:
                    raise HTTPException(503, "Incomplete review run")
                report = json.loads(run["report"])
                if expected_experiment and report.get("experiment") != expected_experiment:
                    raise HTTPException(409, f"Choose a {expected_experiment} run.")
                history = [
                    dict(row)
                    for row in db.execute("SELECT * FROM decisions ORDER BY id")
                ]
                for item in history:
                    item["examples"] = json.loads(item["examples"])
                state = {
                    "revision": len(history),
                    "run_id": run["id"],
                    "frozen": run["frozen"],
                }
                if edit and (
                    run["frozen"]
                    or edit.run_id != run["id"]
                    or edit.revision != len(history)
                ):
                    raise HTTPException(
                        409, "Review frozen or changed. Reload the page."
                    )
                yield db, state, history, report
        except sqlite3.Error as e:
            raise HTTPException(503, "Cannot access review database") from e
        finally:
            db.close()

    @routes.get("/api/ready")
    def ready():
        with session() as (_, state, _, report):
            return {"status": "ready", "run": report["run"], **state}

    @routes.get("/api/training")
    def summary():
        with session() as (db, state, history, report):
            groups = [
                dict(r)
                for r in db.execute("""SELECT cid,status,count(*) AS size
             FROM events WHERE phase='review' GROUP BY status,cid ORDER BY size DESC""")
            ]
            latest = {r["target"]: r["decision"] for r in history}
            inherited = None
            if state["frozen"]:
                inherited = sum(
                    n
                    for cid, n in db.execute("""SELECT cid,count(*) FROM events
                WHERE phase='future' AND cid IS NOT NULL GROUP BY cid""")
                    if latest.get(f"c{cid}") in RISK
                )
            return {
                **state,
                "run": report["run"],
                "experiment": report["experiment"],
                "sampled": report["sampled"],
                "device": report["device"],
                "best_epoch": report["best_epoch"],
                "groups": groups,
                "history": history,
                "inherited": inherited,
            }

    @routes.get("/api/training/events")
    def events(
        phase: Literal["review", "future"] = "review",
        group: str = "",
        offset: int = Query(0, ge=0),
        limit: int = Query(25, ge=1, le=100),
    ):
        with session() as (db, state, history, _):
            if phase == "future" and not state["frozen"]:
                raise HTTPException(409, "Freeze review first")
            latest = {r["target"]: r for r in history}
            where = "phase=?"
            params = [phase]
            if group:
                where += " AND coalesce('c'||cid,status)=?"
                params.append(group)
            total = db.execute(
                "SELECT count(*) FROM events WHERE " + where, params
            ).fetchone()[0]
            rows = []
            for line, cid, data in db.execute(
                "SELECT line,cid,data FROM events WHERE "
                + where
                + " ORDER BY line LIMIT ? OFFSET ?",
                (*params, limit, offset),
            ):
                row = json.loads(data)
                row.pop("vector", None)
                key = f"c{cid}" if cid is not None else f"e{line}"
                decision = latest.get(key, {})
                risk = RISK.get(decision.get("decision"))
                origin = "manual review"
                if risk is not None:
                    origin = "direct" if line in decision["examples"] else "inherited"
                rows.append(
                    {
                        **row,
                        "risk": risk,
                        "origin": origin,
                        "decision": decision.get("decision"),
                    }
                )
            return {"total": total, "items": rows, **state}

    @routes.post("/api/training/review")
    def review(body: Review):
        with session(body) as (db, state, _, _report):
            if not body.reviewer.strip():
                raise HTTPException(422, "Reviewer required")
            keys = set()
            for line in body.examples:
                row = db.execute(
                    "SELECT cid FROM events WHERE line=? AND phase='review'", (line,)
                ).fetchone()
                if not row:
                    raise HTTPException(422, "Unknown review example")
                keys.add(f"c{row[0]}" if row[0] is not None else f"e{line}")
            if len(keys) != 1:
                raise HTTPException(
                    422, "Select one cluster or one individual referral"
                )
            db.execute(
                "INSERT INTO decisions(target,decision,reviewer,examples,note,created) VALUES(?,?,?,?,?,?)",
                (
                    keys.pop(),
                    body.decision,
                    body.reviewer.strip(),
                    json.dumps(body.examples),
                    body.note,
                    now(),
                ),
            )
            return {"revision": state["revision"] + 1}

    @routes.post("/api/training/freeze")
    def freeze(body: Revision):
        with session(body) as (db, _state, history, _):
            if not history:
                raise HTTPException(409, "Review at least one example first")
            db.execute("UPDATE run SET frozen=?", (now(),))
            return {"frozen": True}

    return routes
