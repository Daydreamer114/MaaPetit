use super::*;
use serde_json::json;
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicUsize, Ordering};

static COUNTER: AtomicUsize = AtomicUsize::new(0);

/// A fresh folder under the system temp directory, removed on drop.
struct TempDir(PathBuf);

impl TempDir {
    fn new(label: &str) -> Self {
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "maapetit_calibration_check_{label}_{}_{n}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Write `content` at `rel` under `base`.
fn put(base: &Path, rel: &str, content: &[u8]) {
    let path = data_path(base, rel);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(&path, content).unwrap();
}

fn cast_aim(mode: &str, x: f64, y: f64) -> String {
    format!(
        r#"{{"version": 1, "observer": "cast_reticle_v1", "mode": "{mode}", "content_size": [1280, 720], "x": {x}, "y": {y}, "observed": [true, true], "needs_local": false}}"#
    )
}

const LOCAL_TABLE: &str = r#"{"version": 1, "observer": "cast_reticle_v1", "mode": "pond", "content_size": [1280, 720], "points": [{"x": 100, "y": 200, "mouse_per_screen_px_x": 3.1, "mouse_per_screen_px_y": 2.9, "samples": 3, "confidence": 0.8}, {"x": 900, "y": 500, "mouse_per_screen_px_x": 3.3, "mouse_per_screen_px_y": 3.0}]}"#;
const FLICK: &str = r#"{"version": 2, "x": 2.5, "y": null}"#;
const ISLAND: &str = r#"{"v_walk_px_s": 58.2, "v_sprint_px_s": 82.6, "deg_per_mouse_px": 0.10129, "dpp_source": "measured", "calibrated": true, "source": "multi_speed_auto"}"#;
const ISLAND_DEFAULTS: &str = r#"{"v_walk_px_s": 77.97, "v_sprint_px_s": 110.61, "v_slow_walk_px_s": 22.85, "deg_per_mouse_px": 0.046, "dpp_source": "default", "y_speed_scale": 1.0, "calibrated": false, "source": "default"}"#;
const PROFILE: &str = r#"{"self_player_name": "old", "updated_at": "2026-11-01T09:00:00", "deg_per_mouse_px": 0.10129, "deg_per_mouse_px_updated_at": "2026-11-01T10:00:00"}"#;

fn placed(path: &str) -> Option<(&'static str, String)> {
    let parts: Vec<&str> = path.split('/').collect();
    match registry::place(&parts) {
        Placement::Known { kind, target, .. } => Some((kind.rule.kind, target)),
        _ => None,
    }
}

fn unplaced(path: &str) -> Option<(Reason, Option<&'static str>)> {
    let parts: Vec<&str> = path.split('/').collect();
    match registry::place(&parts) {
        Placement::Unplaced { reason, kind } => Some((reason, kind.map(|kind| kind.rule.kind))),
        _ => None,
    }
}

#[test]
fn files_are_placed_by_name_and_folders() {
    let known = [
        ("old/config/cast_aim_v2/pond-1280x720.json", "castAimGlobal", "config/cast_aim_v2/pond-1280x720.json"),
        ("cast_aim_v2/local-coastal-1920x1080.json", "castAimLocal", "config/cast_aim_v2/local-coastal-1920x1080.json"),
        ("bak/flick_calibration/pond-2560x1440.json", "flickLegacy", "config/flick_calibration/pond-2560x1440.json"),
        ("old/cache/islands/星布小岛_a1b2c3d4/calibration.json", "islandMotion", "cache/islands/星布小岛_a1b2c3d4/calibration.json"),
        ("old/cache/player_profile.json", "crossIslandPrior", "cache/player_profile.json"),
        // Windows names ignore case; the target uses the agent's spelling.
        ("Config/Cast_Aim_V2/Pond-1280X720.JSON", "castAimGlobal", "config/cast_aim_v2/pond-1280x720.json"),
    ];
    for (path, kind, target) in known {
        assert_eq!(placed(path), Some((kind, target.to_owned())), "{path}");
    }
    // A name alone never decides where a file goes.
    assert_eq!(unplaced("backup/pond-1280x720.json"), Some((Reason::UnknownLocation, None)));
    assert_eq!(
        unplaced("backup/calibration.json"),
        Some((Reason::UnknownLocation, Some("islandMotion")))
    );
    assert_eq!(
        unplaced("old/player_profile.json"),
        Some((Reason::UnknownLocation, Some("crossIslandPrior")))
    );
    // Island ids follow the minimap rule.
    for island in ["CON", "a b", "lpt1"] {
        let path = format!("cache/islands/{island}/calibration.json");
        assert_eq!(unplaced(&path), Some((Reason::UnknownLocation, Some("islandMotion"))), "{path}");
    }
    assert_eq!(unplaced("config/cast_aim_v2/notes.json"), Some((Reason::UnknownName, None)));
    assert_eq!(unplaced("config/cast_aim_v2/pond-0720x1280.json"), Some((Reason::UnknownName, None)));
    assert!(matches!(registry::place(&["config", "mxu-MaaPetit.json"]), Placement::Unrelated));
    assert!(matches!(
        registry::place(&["cache", "islands", "abc_12345678", "pano_meta.json"]),
        Placement::Unrelated
    ));
    assert!(matches!(registry::place(&["cast_aim_v2", "说明"]), Placement::Unrelated));
}

#[test]
fn every_rule_is_anchored_by_structure() {
    let mut kinds = BTreeSet::new();
    for kind in registry::kinds() {
        let rule = kind.rule;
        assert!(kinds.insert(rule.kind), "duplicate kind {}", rule.kind);
        let segments: Vec<&str> = rule.target.split('/').collect();
        assert!(rule.anchor >= 2 && rule.anchor <= segments.len(), "{}", rule.kind);
        // Every slot is inside the anchor, so a match fills in the whole target.
        for segment in &segments[..segments.len() - rule.anchor] {
            assert!(!segment.contains('{'), "{}", rule.kind);
        }
        let sample = rule
            .target
            .replace("{mode}", "pond")
            .replace("{width}", "1280")
            .replace("{height}", "720")
            .replace("{island_id}", "abc_12345678");
        assert_eq!(placed(&sample), Some((rule.kind, sample.clone())));
    }
}

/// Validate `content` as the file at `path`, which must be placed as `kind`.
fn validated(kind: &str, path: &str, content: &str) -> Result<Value, Reason> {
    let parts: Vec<&str> = path.split('/').collect();
    let Placement::Known {
        kind: found,
        captures,
        ..
    } = registry::place(&parts)
    else {
        panic!("{path} is not placed");
    };
    assert_eq!(found.rule.kind, kind);
    let value: Value = serde_json::from_str(content).unwrap();
    found
        .validate(&captures, &value)
        .map(|accepted| accepted.summary)
        .map_err(|reject| reject.reason)
}

#[test]
fn validators_follow_the_agent_loaders() {
    let global = "config/cast_aim_v2/pond-1280x720.json";
    assert_eq!(
        validated("castAimGlobal", global, &cast_aim("pond", 3.2, 2.8)),
        Ok(json!({"x": 3.2, "y": 2.8}))
    );
    assert_eq!(
        validated("castAimGlobal", global, r#"{"version": 1, "observer": "cast_reticle_v1", "x": 3.2}"#),
        Ok(json!({"x": 3.2}))
    );
    for (content, reason) in [
        (r#"{"version": 1.0, "observer": "cast_reticle_v1", "x": 3.2}"#, Reason::UnsupportedVersion),
        (r#"{"version": 2, "observer": "cast_reticle_v1", "x": 3.2}"#, Reason::UnsupportedVersion),
        (r#"{"version": 1, "observer": "flick_v0", "x": 3.2}"#, Reason::UnsupportedVersion),
        (r#"{"version": 1, "observer": "cast_reticle_v1", "mode": "coastal", "x": 3.2}"#, Reason::Mismatch),
        (
            r#"{"version": 1, "observer": "cast_reticle_v1", "content_size": [1920, 1080], "x": 3.2}"#,
            Reason::Mismatch,
        ),
        (r#"{"version": 1, "observer": "cast_reticle_v1", "x": 41}"#, Reason::OutOfRange),
        (r#"{"version": 1, "observer": "cast_reticle_v1", "x": true}"#, Reason::InvalidFormat),
        (r#"{"version": 1, "observer": "cast_reticle_v1", "x": null, "y": null}"#, Reason::NoCalibration),
        ("[1, 2]", Reason::InvalidFormat),
    ] {
        assert_eq!(validated("castAimGlobal", global, content), Err(reason), "{content}");
    }

    let local = "config/cast_aim_v2/local-pond-1280x720.json";
    assert_eq!(validated("castAimLocal", local, LOCAL_TABLE), Ok(json!({"points": 2})));
    let point = r#"{"x": 1, "y": 2, "mouse_per_screen_px_x": 3, "mouse_per_screen_px_y": 3}"#;
    let one_point = format!(r#"{{"version": 1, "observer": "cast_reticle_v1", "points": [{point}]}}"#);
    assert_eq!(validated("castAimLocal", local, &one_point), Err(Reason::NoCalibration));
    let off_screen = format!(
        r#"{{"version": 1, "observer": "cast_reticle_v1", "points": [{point}, {{"x": 1300, "y": 2, "mouse_per_screen_px_x": 3, "mouse_per_screen_px_y": 3}}]}}"#
    );
    assert_eq!(validated("castAimLocal", local, &off_screen), Err(Reason::OutOfRange));

    let flick = "config/flick_calibration/pond-1280x720.json";
    assert_eq!(validated("flickLegacy", flick, FLICK), Ok(json!({"x": 2.5})));
    assert_eq!(validated("flickLegacy", flick, r#"{"version": 2, "x": 2.5}"#), Err(Reason::InvalidFormat));
    assert_eq!(validated("flickLegacy", flick, r#"{"version": 2, "x": 12, "y": 2}"#), Err(Reason::OutOfRange));
    assert_eq!(validated("flickLegacy", flick, r#"{"version": 1, "x": 2, "y": 2}"#), Err(Reason::UnsupportedVersion));

    let island = "cache/islands/abc_12345678/calibration.json";
    assert_eq!(
        validated("islandMotion", island, ISLAND),
        Ok(json!({"walk": 58.2, "sprint": 82.6, "degPerMousePx": 0.10129, "dppMeasured": true}))
    );
    // The agent writes a file of defaults for every island it maps.
    assert_eq!(validated("islandMotion", island, ISLAND_DEFAULTS), Err(Reason::NoCalibration));
    // Without `dpp_source`, a turn rate counts as measured only in a calibrated file.
    assert!(validated("islandMotion", island, r#"{"deg_per_mouse_px": 0.1, "calibrated": true}"#).is_ok());
    assert_eq!(
        validated("islandMotion", island, r#"{"deg_per_mouse_px": 0.1, "calibrated": false}"#),
        Err(Reason::NoCalibration)
    );
    // Online learning changes speeds without marking the file calibrated.
    assert!(validated("islandMotion", island, r#"{"v_walk_px_s": 61.5, "calibrated": false}"#).is_ok());

    let profile = "cache/player_profile.json";
    assert_eq!(validated("crossIslandPrior", profile, PROFILE), Ok(json!({"degPerMousePx": 0.10129})));
    assert_eq!(
        validated("crossIslandPrior", profile, r#"{"self_player_name": "old"}"#),
        Err(Reason::NoCalibration)
    );
    assert_eq!(
        validated("crossIslandPrior", profile, r#"{"deg_per_mouse_px": 0.5}"#),
        Err(Reason::OutOfRange)
    );
}


/// The verdict on one file: path, status, reason and where it belongs.
type Verdict<'a> = (&'a str, Status, Option<Reason>, Option<&'a str>);

fn verdicts(report: &CheckReport) -> Vec<Verdict<'_>> {
    report
        .files
        .iter()
        .map(|file| (file.path.as_str(), file.status, file.reason, file.expected.as_deref()))
        .collect()
}

#[test]
fn check_reports_each_file_in_the_calibration_folders() {
    let data = TempDir::new("check");
    let base = data.path();
    put(base, "config/cast_aim_v2/pond-1280x720.json", cast_aim("pond", 3.2, 2.8).as_bytes());
    // The agent reads cast aim files as plain UTF-8.
    let with_bom = format!("\u{feff}{}", cast_aim("coastal", 3.0, 2.7));
    put(base, "config/cast_aim_v2/coastal-1280x720.json", with_bom.as_bytes());
    put(base, "config/cast_aim_v2/local-pond-1280x720.json", LOCAL_TABLE.as_bytes());
    put(base, "config/cast_aim_v2/notes.json", b"{}");
    put(base, "config/cast_aim_v2/pond-1920x1080.json", b"{ broken");
    // Copies one folder too deep, or in the other calibration folder.
    put(base, "config/cast_aim_v2/cast_aim_v2/pond-2560x1440.json", b"{}");
    put(base, "config/cast_aim_v2/old/coastal-1920x1080.json", b"{}");
    put(base, "config/flick_calibration/local-pond-1280x720.json", LOCAL_TABLE.as_bytes());
    put(base, "config/flick_calibration/pond-1280x720.json", FLICK.as_bytes());
    put(base, "cache/islands/abc_12345678/pano_meta.json", b"{}");
    put(base, "cache/islands/abc_12345678/calibration.json", ISLAND.as_bytes());
    put(base, "cache/islands/abc_12345678/backup/calibration.json", ISLAND.as_bytes());
    put(base, "cache/islands/calibration.json", ISLAND.as_bytes());
    put(base, "cache/islands/def_87654321/pano_meta.json", b"{}");
    put(base, "cache/islands/def_87654321/calibration.json", ISLAND_DEFAULTS.as_bytes());
    // The agent ignores an island it has no map of, and a map scan overwrites it.
    put(base, "cache/islands/fed_00000000/calibration.json", ISLAND.as_bytes());
    // Island calibration files may carry a BOM.
    let profile = format!("\u{feff}{PROFILE}");
    put(base, "cache/player_profile.json", profile.as_bytes());

    let report = check_at(base);
    assert!(!report.truncated);
    use Reason::*;
    use Status::*;
    assert_eq!(
        verdicts(&report),
        [
            (
                "config/cast_aim_v2/cast_aim_v2/pond-2560x1440.json",
                Invalid,
                Some(Misplaced),
                Some("config/cast_aim_v2/pond-2560x1440.json"),
            ),
            ("config/cast_aim_v2/coastal-1280x720.json", Invalid, Some(ByteOrderMark), None),
            ("config/cast_aim_v2/local-pond-1280x720.json", Valid, None, None),
            ("config/cast_aim_v2/notes.json", Invalid, Some(UnknownName), None),
            (
                "config/cast_aim_v2/old/coastal-1920x1080.json",
                Invalid,
                Some(Misplaced),
                Some("config/cast_aim_v2/coastal-1920x1080.json"),
            ),
            ("config/cast_aim_v2/pond-1280x720.json", Valid, None, None),
            ("config/cast_aim_v2/pond-1920x1080.json", Invalid, Some(InvalidJson), None),
            (
                "config/flick_calibration/local-pond-1280x720.json",
                Invalid,
                Some(Misplaced),
                Some("config/cast_aim_v2/local-pond-1280x720.json"),
            ),
            ("config/flick_calibration/pond-1280x720.json", Valid, None, None),
            (
                "cache/islands/abc_12345678/backup/calibration.json",
                Invalid,
                Some(Misplaced),
                Some("cache/islands/abc_12345678/calibration.json"),
            ),
            ("cache/islands/abc_12345678/calibration.json", Valid, None, None),
            ("cache/islands/calibration.json", Invalid, Some(UnknownLocation), None),
            ("cache/islands/def_87654321/calibration.json", Default, Some(NoCalibration), None),
            ("cache/islands/fed_00000000/calibration.json", Invalid, Some(CompanionMissing), None),
            ("cache/player_profile.json", Valid, None, None),
        ]
    );

    let file = |path: &str| report.files.iter().find(|file| file.path == path).unwrap();
    let global = file("config/cast_aim_v2/pond-1280x720.json");
    assert_eq!(global.kind, Some("castAimGlobal"));
    assert_eq!(global.summary, Some(json!({"x": 3.2, "y": 2.8})));
    assert_eq!(global.params.get("mode").map(String::as_str), Some("pond"));
    assert!(global.modified.is_some());
    let unmapped = file("cache/islands/fed_00000000/calibration.json");
    assert_eq!(unmapped.detail.as_deref(), Some("cache/islands/fed_00000000/pano_meta.json"));
    // The values still show, so the user sees what would be lost.
    assert!(unmapped.summary.is_some());
    assert_eq!(file("cache/islands/calibration.json").kind, Some("islandMotion"));
    assert_eq!(file("cache/player_profile.json").summary, Some(json!({"degPerMousePx": 0.10129})));
}

#[test]
fn check_reads_only_the_calibration_folders() {
    let data = TempDir::new("only");
    let base = data.path();
    let valid = cast_aim("pond", 3.2, 2.8);
    put(base, "config/pond-1280x720.json", valid.as_bytes());
    put(base, "config/mxu-MaaPetit.json", b"{}");
    put(base, "cache/calibration.json", ISLAND.as_bytes());
    put(base, "cache/webview_data/EBWebView/calibration.json", ISLAND.as_bytes());
    put(base, "debug/config/cast_aim_v2/pond-1280x720.json", valid.as_bytes());
    // Deeper than one folder below its place.
    put(base, "config/cast_aim_v2/a/b/pond-1280x720.json", valid.as_bytes());
    assert!(check_at(base).files.is_empty());

    // A profile without a view turn rate holds no calibration, which is no error.
    put(base, "cache/player_profile.json", br#"{"self_player_name": "new"}"#);
    let report = check_at(base);
    assert_eq!(
        verdicts(&report),
        [("cache/player_profile.json", Status::Default, Some(Reason::NoCalibration), None)]
    );
}

#[test]
fn layout_lists_each_kind_with_what_is_present() {
    let data = TempDir::new("layout");
    put(data.path(), "config/cast_aim_v2/pond-1280x720.json", b"{}");
    put(data.path(), "config/cast_aim_v2/local-pond-1280x720.json", b"{}");
    put(data.path(), "cache/islands/abc_12345678/calibration.json", b"{}");
    put(data.path(), "cache/islands/def_87654321/pano_meta.json", b"{}");
    let layout = layout_at(data.path());
    let kinds: Vec<(&str, &str, &str, usize)> = layout
        .kinds
        .iter()
        .map(|kind| (kind.kind, kind.dir.as_str(), kind.open_dir.as_str(), kind.present))
        .collect();
    assert_eq!(
        kinds,
        [
            ("castAimGlobal", "config/cast_aim_v2", "config/cast_aim_v2", 1),
            ("castAimLocal", "config/cast_aim_v2", "config/cast_aim_v2", 1),
            ("flickLegacy", "config/flick_calibration", "config", 0),
            ("islandMotion", "cache/islands", "cache/islands", 1),
            ("crossIslandPrior", "cache", "cache", 0),
        ]
    );
}
