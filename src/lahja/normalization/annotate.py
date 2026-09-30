"""Deterministic hints about dates and times in a caller's utterance.

The hints are appended to the caller's words for the LLM; the words themselves
are never rewritten.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

from lahja.normalization.dates import DateMatch, find_dates, weekday_ar
from lahja.normalization.times import TimeMatch, find_times


@dataclass(frozen=True)
class Annotation:
    dates: list[DateMatch]
    times: list[TimeMatch]
    closed_weekdays: frozenset[int] = field(default_factory=frozenset)

    def lines(self) -> list[str]:
        out: list[str] = []
        for d in self.dates:
            if d.end is None:
                line = f'date "{d.source}" → {d.start.isoformat()} ({weekday_ar(d.start)})'
                if d.start.weekday() in self.closed_weekdays:
                    line += " — clinic closed that day"
            else:
                line = (
                    f'date range "{d.source}" → {d.start.isoformat()} ({weekday_ar(d.start)})'
                    f" to {d.end.isoformat()} ({weekday_ar(d.end)})"
                )
            out.append(line + (" [caller is rejecting this date]" if d.negated else ""))
        for t in self.times:
            if t.end is None:
                line = f'time "{t.source}" → {t.start:%H:%M}'
            else:
                line = f'time window "{t.source}" → {t.start:%H:%M}-{t.end:%H:%M}'
            out.append(line + (" [caller is rejecting this time]" if t.negated else ""))
        return out


def annotate(text: str, today: date, closed_weekdays: frozenset[int] = frozenset()) -> Annotation:
    return Annotation(find_dates(text, today), find_times(text), closed_weekdays)
