//! Whether new work may start on a subscription now.
//!
//! A plan's use for the week may be on a straight line: from nothing when its week began to `percent` after `hours`.
//! New work starts below that line. Work that has begun goes on: the router says how things stand and refuses nothing.
//!
//! `src/krepis/router_host/plan_line.py` says the same for LiteLLM, and goes with it. Until then `tests/plan_line_cases.json`
//! holds both to the same answers.

use crate::fault::{Fault, Result, Told};
use serde::{Deserialize, Deserializer, de::Error};
use serde_json::{Value, json};
use std::time::{Duration, SystemTime};

/// A record older than this says nothing about now.
const FRESH: Duration = Duration::from_secs(6 * 3600);

#[derive(Clone, Copy, Deserialize)]
pub struct Line {
    percent: f64,
    hours: f64,
}

/// What a plan's meter wrote last.
#[derive(Deserialize)]
pub struct Record {
    #[serde(deserialize_with = "time")]
    utc: SystemTime,
    weekly: Week,
}

#[derive(Deserialize)]
struct Week {
    used_percent: f64,
    #[serde(deserialize_with = "time")]
    week_start: SystemTime,
    #[serde(deserialize_with = "time")]
    resets_at: SystemTime,
}

fn time<'a, D: Deserializer<'a>>(from: D) -> std::result::Result<SystemTime, D::Error> {
    humantime::parse_rfc3339_weak(&String::deserialize(from)?.replace("+00:00", "Z")).map_err(D::Error::custom)
}

impl Line {
    pub fn read(text: &str, table: &str) -> Result<Self> {
        let line: Self = text
            .parse::<toml::Table>()
            .told("the usage line's file")?
            .remove(table)
            .told("no usage line")?
            .try_into()
            .told("the usage line")?;
        if !(line.percent > 0.0 && line.percent <= 100.0 && line.hours > 0.0 && line.hours <= 168.0) {
            return Err(Fault::new("not a usage line"));
        }
        Ok(line)
    }
}

/// Why a record says nothing about now.
pub fn unusable(record: &Record, now: SystemTime) -> Option<&'static str> {
    let week = &record.weekly;
    if record.utc + FRESH < now {
        Some("stale")
    } else if now < week.week_start || now >= week.resets_at {
        Some("another week")
    } else if week.used_percent.is_nan() || week.used_percent < 0.0 {
        Some("not a use")
    } else {
        None
    }
}

/// `open` is true or false, or null if it can't be told; then nothing may start either.
pub fn standing(record: Option<&Record>, line: Option<Line>, now: SystemTime) -> Value {
    let (Some(record), Some(line)) = (record.filter(|r| unusable(r, now).is_none()), line) else {
        return json!({"open": null});
    };
    let week = &record.weekly;
    let mut until = week.resets_at;
    if week.used_percent < line.percent {
        until = until
            .min(week.week_start + Duration::from_secs_f64(week.used_percent * line.hours * 3600.0 / line.percent));
    }
    if now >= until {
        json!({"open": true})
    } else {
        json!({"open": false, "resets_at": humantime::format_rfc3339_seconds(until).to_string()})
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Deserialize)]
    struct Case {
        name: String,
        record: Option<Record>,
        limits: String,
        #[serde(deserialize_with = "time")]
        now: SystemTime,
        said: Value,
    }

    #[test]
    fn new_work_starts_only_below_the_line_and_never_when_that_is_unknown() {
        let cases: Vec<Case> = serde_json::from_str(include_str!("../../tests/plan_line_cases.json")).unwrap();
        for case in cases {
            let line = Line::read(&case.limits, "x-usage-line").ok();
            assert_eq!(
                standing(case.record.as_ref(), line, case.now),
                case.said,
                "{}",
                case.name
            );
        }
    }
}
