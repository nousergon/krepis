//! Whether new work may start on a subscription now.
//!
//! A plan's use for the week may be on a straight line: from nothing when its week began to `percent` after `hours`.
//! New work starts below that line. Work that has begun goes on: the router says how things stand and refuses nothing.

use anyhow::{Context, Result};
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

fn time<'a, D: Deserializer<'a>>(from: D) -> Result<SystemTime, D::Error> {
    humantime::parse_rfc3339_weak(&String::deserialize(from)?.replace("+00:00", "Z")).map_err(D::Error::custom)
}

impl Line {
    pub fn read(text: &str, table: &str) -> Result<Self> {
        let line: Self = text
            .parse::<toml::Table>()?
            .remove(table)
            .context("no usage line")?
            .try_into()?;
        anyhow::ensure!(
            line.percent > 0.0 && line.percent <= 100.0 && line.hours > 0.0 && line.hours <= 168.0,
            "not a usage line"
        );
        Ok(line)
    }
}

/// `open` is true or false, or null if it can't be told; then nothing may start either.
pub fn standing(record: Option<&Record>, line: Option<Line>, now: SystemTime) -> Value {
    let unknown = json!({"open": null});
    let (Some(record), Some(line)) = (record, line) else {
        return unknown;
    };
    let week = &record.weekly;
    if record.utc + FRESH < now
        || now < week.week_start
        || now >= week.resets_at
        || week.used_percent.is_nan()
        || week.used_percent < 0.0
    {
        return unknown;
    }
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

    fn at(text: &str) -> SystemTime {
        humantime::parse_rfc3339(text).unwrap()
    }

    fn record(used: f64) -> Record {
        serde_json::from_value(json!({"utc": "2028-01-05T11:00:00.5+00:00", "weekly": {
            "used_percent": used, "week_start": "2028-01-03T00:00:00Z", "resets_at": "2028-01-10T00:00:00Z"}}))
        .unwrap()
    }

    #[test]
    fn a_plan_opens_when_its_line_reaches_what_is_used() {
        let line = Line::read("[x]\npercent = 98\nhours = 153", "x").unwrap();
        let now = at("2028-01-05T12:00:00Z"); // 60 of 153 hours: 38.4 percent
        assert_eq!(standing(Some(&record(38.0)), Some(line), now), json!({"open": true}));
        assert_eq!(
            standing(Some(&record(49.0)), Some(line), now),
            json!({"open": false, "resets_at": "2028-01-06T04:30:00Z"})
        );
        assert_eq!(
            standing(Some(&record(99.0)), Some(line), now),
            json!({"open": false, "resets_at": "2028-01-10T00:00:00Z"})
        );
    }

    #[test]
    fn a_plan_is_not_open_when_its_use_or_line_is_unknown() {
        let line = Line::read("[x]\npercent = 98\nhours = 153", "x").unwrap();
        for (record, line, now) in [
            (Some(record(1.0)), Some(line), "2028-01-05T17:00:01Z"),
            (None, Some(line), "2028-01-05T12:00:00Z"),
            (Some(record(1.0)), None, "2028-01-05T12:00:00Z"),
            (Some(record(1.0)), Some(line), "2028-01-02T12:00:00Z"),
        ] {
            assert_eq!(standing(record.as_ref(), line, at(now)), json!({"open": null}));
        }
        assert!(Line::read("[x]\npercent = 0\nhours = 153", "x").is_err());
    }
}
