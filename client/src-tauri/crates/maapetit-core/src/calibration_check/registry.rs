//! Calibration file kinds the check knows.
//!
//! A kind is one [`Rule`]: where its files live under the data directory, how many
//! trailing path components identify one, and how the agent reads it. A new calibration
//! file only needs a rule in [`RULES`]: the check and the settings page take everything
//! else from this table.

use regex::Regex;
use serde::Serialize;
use serde_json::{Map, Value};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::OnceLock;

/// Values of the `{slot}`s in a matched path, in canonical form.
pub(crate) type Captures = BTreeMap<&'static str, String>;

/// Slots a target may use, with what each matches inside one path component.
const SLOTS: &[(&str, &str)] = &[
    ("mode", "coastal|pond"),
    ("width", "[1-9][0-9]{0,4}"),
    ("height", "[1-9][0-9]{0,4}"),
    ("island_id", ".+"),
];

/// Why the agent does not use a file. The page shows a message for each.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum Reason {
    Unreadable,
    TooLarge,
    /// The agent reads this kind as plain UTF-8, which fails on a byte order mark.
    ByteOrderMark,
    InvalidJson,
    InvalidFormat,
    UnsupportedVersion,
    Mismatch,
    OutOfRange,
    /// Valid, but every value is a default: nothing was measured yet.
    NoCalibration,
    /// A calibration file in a folder the agent does not read.
    Misplaced,
    UnknownLocation,
    UnknownName,
    Ambiguous,
    CompanionMissing,
}

/// A file the agent does not use, and the value or path that shows why.
#[derive(Debug, PartialEq)]
pub(crate) struct Reject {
    pub reason: Reason,
    pub detail: Option<String>,
}

impl Reject {
    pub(crate) fn new(reason: Reason, detail: impl Into<String>) -> Self {
        Self { reason, detail: Some(detail.into()) }
    }
}

/// A valid file: the values the page shows.
#[derive(Debug)]
pub(crate) struct Accepted {
    pub summary: Value,
}

/// One kind of calibration file.
pub(crate) struct Rule {
    /// Stable id the page translates.
    pub kind: &'static str,
    /// Path under the data directory. A `{slot}` matches part of one component.
    pub target: &'static str,
    /// Trailing components of a found file that must match the end of `target`.
    /// At least the file name and its folder, so a name alone never decides the target.
    pub anchor: usize,
    /// The agent reads the file as `utf-8-sig`, so a byte order mark does no harm.
    pub accepts_bom: bool,
    /// A file that must sit next to the target, because the agent ignores the target
    /// without it and later replaces it.
    pub requires: Option<&'static str>,
    validate: fn(&Captures, &Map<String, Value>) -> Result<Accepted, Reject>,
}

/// The registry. Add a rule here to support a new calibration file.
pub(crate) const RULES: &[Rule] = &[
    Rule {
        kind: "castAimGlobal",
        target: "config/cast_aim_v2/{mode}-{width}x{height}.json",
        anchor: 2,
        accepts_bom: false,
        requires: None,
        validate: cast_aim_global,
    },
    Rule {
        kind: "castAimLocal",
        target: "config/cast_aim_v2/local-{mode}-{width}x{height}.json",
        anchor: 2,
        accepts_bom: false,
        requires: None,
        validate: cast_aim_local,
    },
    Rule {
        kind: "flickLegacy",
        target: "config/flick_calibration/{mode}-{width}x{height}.json",
        anchor: 2,
        accepts_bom: false,
        requires: None,
        validate: flick_legacy,
    },
    Rule {
        kind: "islandMotion",
        target: "cache/islands/{island_id}/calibration.json",
        anchor: 3,
        accepts_bom: true,
        // Islands are listed by their map, and a new map scan writes default
        // calibration for an island folder it did not find.
        requires: Some("pano_meta.json"),
        validate: island_motion,
    },
    Rule {
        kind: "crossIslandPrior",
        target: "cache/player_profile.json",
        anchor: 2,
        accepts_bom: true,
        requires: None,
        validate: cross_island_prior,
    },
];

/// Folders that hold nothing but calibration: an unknown `.json` in one is reported.
const DEDICATED_DIRS: &[&str] = &["cast_aim_v2", "flick_calibration"];

/// One component of a target.
pub(crate) enum Segment {
    Literal(&'static str),
    Pattern(Regex),
}

impl Segment {
    fn compile(template: &'static str) -> Self {
        if !template.contains('{') {
            return Self::Literal(template);
        }
        let mut pattern = String::from("^(?i:");
        let mut rest = template;
        while let Some(start) = rest.find('{') {
            let end = start + rest[start..].find('}').expect("a slot is closed");
            let name = &rest[start + 1..end];
            let (_, slot) = SLOTS
                .iter()
                .find(|(known, _)| *known == name)
                .expect("a slot is known");
            pattern.push_str(&regex::escape(&rest[..start]));
            pattern.push_str(&format!("(?P<{name}>{slot})"));
            rest = &rest[end + 1..];
        }
        pattern.push_str(&regex::escape(rest));
        pattern.push_str(")$");
        Self::Pattern(Regex::new(&pattern).expect("a rule compiles"))
    }

    /// Whether `component` matches, adding its slot values to `captures`.
    pub(crate) fn matches(&self, component: &str, captures: &mut Captures) -> bool {
        match self {
            Self::Literal(literal) => literal.eq_ignore_ascii_case(component),
            Self::Pattern(regex) => {
                let Some(found) = regex.captures(component) else {
                    return false;
                };
                for &(name, _) in SLOTS {
                    if let Some(value) = found.name(name) {
                        let Some(value) = canonical(name, value.as_str()) else {
                            return false;
                        };
                        captures.insert(name, value);
                    }
                }
                true
            }
        }
    }
}

fn canonical(slot: &str, value: &str) -> Option<String> {
    match slot {
        "mode" => Some(value.to_ascii_lowercase()),
        "island_id" => valid_island_id(value).then(|| value.to_owned()),
        _ => Some(value.to_owned()),
    }
}

/// The island id rule of the minimap commands: one plain name that stays in its folder.
pub(crate) fn valid_island_id(id: &str) -> bool {
    let upper = id.to_ascii_uppercase();
    let reserved = matches!(upper.as_str(), "CON" | "PRN" | "AUX" | "NUL")
        || (upper.len() == 4
            && (upper.starts_with("COM") || upper.starts_with("LPT"))
            && matches!(upper.as_bytes()[3], b'1'..=b'9'));
    !id.is_empty()
        && id.chars().count() <= 96
        && id.len() <= 256
        && id
            .chars()
            .all(|c| !c.is_control() && (c.is_alphanumeric() || c == '_' || c == '-'))
        && !reserved
}

/// A rule with its target split into matchable components.
pub(crate) struct Kind {
    pub rule: &'static Rule,
    segments: Vec<Segment>,
}

/// Every kind, in registry order.
pub(crate) fn kinds() -> &'static [Kind] {
    static KINDS: OnceLock<Vec<Kind>> = OnceLock::new();
    KINDS.get_or_init(|| {
        RULES
            .iter()
            .map(|rule| Kind {
                rule,
                segments: rule.target.split('/').map(Segment::compile).collect(),
            })
            .collect()
    })
}

impl Kind {
    fn matches_name(&self, name: &str) -> bool {
        self.segments
            .last()
            .is_some_and(|segment| segment.matches(name, &mut Captures::new()))
    }

    /// Slot values when the anchored end of `path` matches the target.
    fn match_tail(&self, path: &[&str]) -> Option<Captures> {
        let anchor = self.rule.anchor;
        if path.len() < anchor || self.segments.len() < anchor {
            return None;
        }
        let mut captures = Captures::new();
        let segments = &self.segments[self.segments.len() - anchor..];
        let components = &path[path.len() - anchor..];
        let matched = segments
            .iter()
            .zip(components)
            .all(|(segment, component)| segment.matches(component, &mut captures));
        matched.then_some(captures)
    }

    /// The target for `captures`, relative to the data directory, with `/` separators.
    pub(crate) fn render(&self, captures: &Captures) -> String {
        let mut target = self.rule.target.to_owned();
        for (name, value) in captures {
            target = target.replace(&format!("{{{name}}}"), value);
        }
        target
    }

    /// The folder that holds this kind's files: the target up to its first slot.
    pub(crate) fn dir(&self) -> String {
        let parents = &self.segments[..self.segments.len().saturating_sub(1)];
        parents
            .iter()
            .map_while(|segment| match segment {
                Segment::Literal(literal) => Some(*literal),
                Segment::Pattern(_) => None,
            })
            .collect::<Vec<_>>()
            .join("/")
    }

    /// Whether the target is one fixed path rather than a pattern.
    pub(crate) fn is_fixed(&self) -> bool {
        self.segments
            .iter()
            .all(|segment| matches!(segment, Segment::Literal(_)))
    }

    /// Path components from [`Kind::dir`] down to a file of this kind.
    pub(crate) fn depth(&self) -> usize {
        let dir = self.dir();
        let dir_len = dir.split('/').filter(|part| !part.is_empty()).count();
        self.segments.len() - dir_len
    }

    /// The target of a file named `name`, when the name alone fills every slot.
    pub(crate) fn target_for_name(&self, name: &str) -> Option<String> {
        let (last, parents) = self.segments.split_last()?;
        if parents
            .iter()
            .any(|segment| matches!(segment, Segment::Pattern(_)))
        {
            return None;
        }
        let mut captures = Captures::new();
        last.matches(name, &mut captures)
            .then(|| self.render(&captures))
    }

    /// Files of this kind under `data_dir`, judged by name only.
    pub(crate) fn count_in(&self, data_dir: &Path) -> usize {
        fn count(dir: &Path, segments: &[Segment]) -> usize {
            let Some((segment, rest)) = segments.split_first() else {
                return 0;
            };
            if let Segment::Literal(name) = segment {
                let path = dir.join(name);
                return if rest.is_empty() {
                    usize::from(path.is_file())
                } else {
                    count(&path, rest)
                };
            }
            let Ok(entries) = std::fs::read_dir(dir) else {
                return 0;
            };
            entries
                .flatten()
                .filter(|entry| {
                    entry
                        .file_name()
                        .to_str()
                        .is_some_and(|name| segment.matches(name, &mut Captures::new()))
                })
                .map(|entry| match entry.file_type() {
                    Ok(kind) if rest.is_empty() && kind.is_file() => 1,
                    Ok(kind) if !rest.is_empty() && kind.is_dir() => count(&entry.path(), rest),
                    _ => 0,
                })
                .sum()
        }
        count(data_dir, &self.segments)
    }

    /// The companion file the target still lacks in `data_dir`, relative to it.
    pub(crate) fn missing_companion(&self, data_dir: &Path, target: &str) -> Option<String> {
        let companion = self.rule.requires?;
        let rel = match target.rsplit_once('/') {
            Some((dir, _)) => format!("{dir}/{companion}"),
            None => companion.to_owned(),
        };
        let path = rel
            .split('/')
            .fold(data_dir.to_path_buf(), |path, part| path.join(part));
        (!path.is_file()).then_some(rel)
    }

    pub(crate) fn validate(&self, captures: &Captures, value: &Value) -> Result<Accepted, Reject> {
        match value {
            Value::Object(data) => (self.rule.validate)(captures, data),
            _ => Err(Reject::new(Reason::InvalidFormat, "not a JSON object")),
        }
    }
}

/// Where a found file belongs.
pub(crate) enum Placement {
    /// Exactly one kind matches the file and the folders around it.
    Known {
        kind: &'static Kind,
        captures: Captures,
        target: String,
    },
    /// It looks like calibration, but its place in the data directory is unknown.
    Unplaced {
        reason: Reason,
        kind: Option<&'static Kind>,
    },
    /// Not a calibration file.
    Unrelated,
}

/// Place a file by the components of its path, the file name last.
pub(crate) fn place(path: &[&str]) -> Placement {
    let Some(name) = path.last() else {
        return Placement::Unrelated;
    };
    let mut placed = Vec::new();
    let mut named = Vec::new();
    for kind in kinds() {
        if !kind.matches_name(name) {
            continue;
        }
        named.push(kind);
        if let Some(captures) = kind.match_tail(path) {
            placed.push((kind, captures));
        }
    }
    if placed.len() > 1 {
        // Overlapping rules: never pick one silently.
        return Placement::Unplaced {
            reason: Reason::Ambiguous,
            kind: None,
        };
    }
    if let Some((kind, captures)) = placed.pop() {
        let target = kind.render(&captures);
        return Placement::Known { kind, captures, target };
    }
    if !named.is_empty() {
        return Placement::Unplaced {
            reason: Reason::UnknownLocation,
            kind: (named.len() == 1).then(|| named[0]),
        };
    }
    let in_dedicated_dir = path.len() >= 2
        && DEDICATED_DIRS
            .iter()
            .any(|dir| dir.eq_ignore_ascii_case(path[path.len() - 2]));
    let json = name
        .len()
        .checked_sub(5)
        .and_then(|start| name.get(start..))
        .is_some_and(|extension| extension.eq_ignore_ascii_case(".json"));
    if in_dedicated_dir && json {
        Placement::Unplaced {
            reason: Reason::UnknownName,
            kind: None,
        }
    } else {
        Placement::Unrelated
    }
}

// Validators. Each mirrors the agent's loader for the file, so an accepted file is one
// the agent uses, and summarizes the values the page shows.

/// `CastAimGainStore.load_state`: gains per screen pixel, as written by the agent.
const CAST_AIM_GAIN: (f64, f64) = (0.5, 40.0);
/// `FlickCalibration.load`.
const FLICK_GAIN: (f64, f64) = (0.5, 10.0);
/// `island_cache.DEG_PER_MOUSE_PX_MIN/MAX`.
const DEG_PER_MOUSE_PX: (f64, f64) = (0.02, 0.45);
const DEFAULT_DEG_PER_MOUSE_PX: f64 = 0.046;
const CAST_AIM_OBSERVER: &str = "cast_reticle_v1";
/// Motion keys of an island calibration: file key, summary key, the range
/// `motion_calibration.sanitize_calibration_dict` keeps, and `DEFAULT_CALIBRATION`.
const ISLAND_SPEEDS: &[(&str, &str, f64, f64, f64)] = &[
    ("v_walk_px_s", "walk", 14.0, 140.0, 77.97),
    ("v_sprint_px_s", "sprint", 14.0, 220.0, 110.61),
    ("v_slow_walk_px_s", "slowWalk", 3.0, 140.0, 22.85),
    ("y_speed_scale", "ySpeedScale", 0.45, 1.25, 1.0),
];

/// A short form of a value for a reject detail.
fn brief(value: Option<&Value>) -> String {
    let text = value.map_or_else(|| "missing".to_owned(), Value::to_string);
    if text.chars().count() > 40 {
        format!("{}…", text.chars().take(40).collect::<String>())
    } else {
        text
    }
}

fn is_integer(value: &Value) -> bool {
    value.is_i64() || value.is_u64()
}

fn number(value: Option<&Value>) -> Option<f64> {
    value.and_then(Value::as_f64).filter(|v| v.is_finite())
}

/// A gain axis: `null` (not measured) or a number in `range`.
fn gain(
    data: &Map<String, Value>,
    key: &str,
    range: (f64, f64),
    required: bool,
) -> Result<Option<f64>, Reject> {
    match data.get(key) {
        None if required => Err(Reject::new(Reason::InvalidFormat, format!("{key} missing"))),
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(n)) => match n.as_f64() {
            Some(v) if (range.0..=range.1).contains(&v) => Ok(Some(v)),
            _ => Err(Reject::new(Reason::OutOfRange, format!("{key}={n}"))),
        },
        other => Err(Reject::new(
            Reason::InvalidFormat,
            format!("{key}={}", brief(other)),
        )),
    }
}

fn axes(x: Option<f64>, y: Option<f64>) -> Accepted {
    let mut summary = Map::new();
    if let Some(x) = x {
        summary.insert("x".into(), x.into());
    }
    if let Some(y) = y {
        summary.insert("y".into(), y.into());
    }
    Accepted {
        summary: Value::Object(summary),
    }
}

fn check_observer(data: &Map<String, Value>) -> Result<(), Reject> {
    match data.get("observer") {
        Some(Value::String(observer)) if observer == CAST_AIM_OBSERVER => Ok(()),
        other => Err(Reject::new(
            Reason::UnsupportedVersion,
            format!("observer={}", brief(other)),
        )),
    }
}

/// The mode and content size inside a cast aim file must agree with its name.
fn check_shape(captures: &Captures, data: &Map<String, Value>) -> Result<(), Reject> {
    match data.get("mode") {
        None | Some(Value::Null) => {}
        Some(Value::String(mode)) if captures.get("mode") == Some(mode) => {}
        other => {
            return Err(Reject::new(Reason::Mismatch, format!("mode={}", brief(other))));
        }
    }
    let size = ["width", "height"].map(|slot| {
        captures
            .get(slot)
            .and_then(|value| value.parse::<f64>().ok())
    });
    match data.get("content_size") {
        None | Some(Value::Null) => Ok(()),
        Some(Value::Array(pair))
            if pair.len() == 2
                && pair[0].as_f64() == size[0]
                && pair[1].as_f64() == size[1] =>
        {
            Ok(())
        }
        other => Err(Reject::new(
            Reason::Mismatch,
            format!("content_size={}", brief(other)),
        )),
    }
}

fn cast_aim_global(captures: &Captures, data: &Map<String, Value>) -> Result<Accepted, Reject> {
    let version = data.get("version");
    if !version.is_some_and(|v| is_integer(v) && v.as_i64() == Some(1)) {
        return Err(Reject::new(
            Reason::UnsupportedVersion,
            format!("version={}", brief(version)),
        ));
    }
    check_observer(data)?;
    check_shape(captures, data)?;
    let x = gain(data, "x", CAST_AIM_GAIN, false)?;
    let y = gain(data, "y", CAST_AIM_GAIN, false)?;
    if x.is_none() && y.is_none() {
        return Err(Reject::new(Reason::NoCalibration, "x=null, y=null"));
    }
    Ok(axes(x, y))
}

fn cast_aim_local(captures: &Captures, data: &Map<String, Value>) -> Result<Accepted, Reject> {
    let version = data.get("version");
    if number(version) != Some(1.0) {
        return Err(Reject::new(
            Reason::UnsupportedVersion,
            format!("version={}", brief(version)),
        ));
    }
    check_observer(data)?;
    check_shape(captures, data)?;
    let Some(Value::Array(points)) = data.get("points") else {
        return Err(Reject::new(
            Reason::InvalidFormat,
            format!("points={}", brief(data.get("points"))),
        ));
    };
    for (index, point) in points.iter().enumerate() {
        let Value::Object(point) = point else {
            return Err(Reject::new(Reason::InvalidFormat, format!("points[{index}]")));
        };
        for (key, min, max, default) in [
            ("x", 0.0, 1280.0, None),
            ("y", 0.0, 720.0, None),
            ("mouse_per_screen_px_x", CAST_AIM_GAIN.0, CAST_AIM_GAIN.1, None),
            ("mouse_per_screen_px_y", CAST_AIM_GAIN.0, CAST_AIM_GAIN.1, None),
            ("samples", 1.0, f64::MAX, Some(1.0)),
            ("confidence", 0.0, 1.0, Some(1.0)),
        ] {
            let raw = point.get(key);
            let value = match (raw, default) {
                (None, Some(default)) => default,
                _ => number(raw).ok_or_else(|| {
                    Reject::new(
                        Reason::InvalidFormat,
                        format!("points[{index}].{key}={}", brief(raw)),
                    )
                })?,
            };
            // The agent truncates `samples` to an integer before checking it.
            let value = if key == "samples" { value.trunc() } else { value };
            if !(min..=max).contains(&value) {
                return Err(Reject::new(
                    Reason::OutOfRange,
                    format!("points[{index}].{key}={value}"),
                ));
            }
        }
    }
    // `cast_aim_local_gain.MIN_LOCAL_POINTS`: fewer points are never used.
    if points.len() < 2 {
        return Err(Reject::new(
            Reason::NoCalibration,
            format!("points={}", points.len()),
        ));
    }
    let mut summary = Map::new();
    summary.insert("points".into(), points.len().into());
    Ok(Accepted {
        summary: Value::Object(summary),
    })
}

fn flick_legacy(_: &Captures, data: &Map<String, Value>) -> Result<Accepted, Reject> {
    let version = data.get("version");
    if number(version) != Some(2.0) {
        return Err(Reject::new(
            Reason::UnsupportedVersion,
            format!("version={}", brief(version)),
        ));
    }
    let x = gain(data, "x", FLICK_GAIN, true)?;
    let y = gain(data, "y", FLICK_GAIN, true)?;
    if x.is_none() && y.is_none() {
        return Err(Reject::new(Reason::NoCalibration, "x=null, y=null"));
    }
    Ok(axes(x, y))
}

/// Python truthiness of a JSON value.
fn truthy(value: Option<&Value>) -> bool {
    match value {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().is_some_and(|v| v != 0.0),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
    }
}

/// `island_cache.dpp_source_of`: whether the island's view turn rate was measured.
fn dpp_measured(dpp: f64, data: &Map<String, Value>) -> bool {
    let explicit = data
        .get("dpp_source")
        .and_then(Value::as_str)
        .map(|source| source.trim().to_ascii_lowercase());
    match explicit.as_deref() {
        Some("measured") => true,
        Some("default") => false,
        _ => {
            (dpp - DEFAULT_DEG_PER_MOUSE_PX).abs() > 0.02 * DEFAULT_DEG_PER_MOUSE_PX
                && truthy(data.get("calibrated"))
        }
    }
}

/// An island calibration counts only if it holds a value the agent did not default:
/// the agent writes a file of defaults for every island it maps.
fn island_motion(_: &Captures, data: &Map<String, Value>) -> Result<Accepted, Reject> {
    let mut summary = Map::new();
    let mut measured_values = 0;
    for &(key, label, min, max, default) in ISLAND_SPEEDS {
        let Some(value) = number(data.get(key)) else {
            continue;
        };
        summary.insert(label.into(), value.into());
        if (min..=max).contains(&value) && (value - default).abs() > 1e-6 {
            measured_values += 1;
        }
    }
    if let Some(dpp) = number(data.get("deg_per_mouse_px")) {
        let measured =
            (DEG_PER_MOUSE_PX.0..=DEG_PER_MOUSE_PX.1).contains(&dpp) && dpp_measured(dpp, data);
        summary.insert("degPerMousePx".into(), dpp.into());
        summary.insert("dppMeasured".into(), measured.into());
        measured_values += u32::from(measured);
    }
    if measured_values == 0 {
        return Err(Reject::new(Reason::NoCalibration, "default values only"));
    }
    Ok(Accepted {
        summary: Value::Object(summary),
    })
}

/// `island_cache.machine_dpp_prior`: the view turn rate measured on any island.
fn cross_island_prior(_: &Captures, data: &Map<String, Value>) -> Result<Accepted, Reject> {
    let raw = data.get("deg_per_mouse_px");
    let dpp = match raw {
        None | Some(Value::Null) => {
            return Err(Reject::new(Reason::NoCalibration, "deg_per_mouse_px missing"));
        }
        Some(Value::Number(n)) => n.as_f64().unwrap_or(f64::NAN),
        other => {
            return Err(Reject::new(
                Reason::InvalidFormat,
                format!("deg_per_mouse_px={}", brief(other)),
            ));
        }
    };
    if !(DEG_PER_MOUSE_PX.0..=DEG_PER_MOUSE_PX.1).contains(&dpp) {
        return Err(Reject::new(
            Reason::OutOfRange,
            format!("deg_per_mouse_px={dpp}"),
        ));
    }
    let mut summary = Map::new();
    summary.insert("degPerMousePx".into(), dpp.into());
    Ok(Accepted {
        summary: Value::Object(summary),
    })
}
