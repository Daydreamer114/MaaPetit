use super::*;
use chrono::TimeZone;
use serde_json::json;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, SystemTime};

static COUNTER: AtomicUsize = AtomicUsize::new(0);

/// A fresh folder under the system temp directory, removed on drop.
struct TempDir(PathBuf);

impl TempDir {
    fn new(label: &str) -> Self {
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "maapetit_calibration_import_{label}_{}_{n}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }

    fn root(&self) -> String {
        self.0.to_str().unwrap().to_owned()
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Write `content` at `rel` under `base`, last modified `age_days` ago.
fn put(base: &Path, rel: &str, content: &str, age_days: u64) {
    let path = data_path(base, rel);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(&path, content).unwrap();
    let time = SystemTime::now() - Duration::from_secs(age_days * 86_400);
    fs::File::options()
        .write(true)
        .open(&path)
        .unwrap()
        .set_modified(time)
        .unwrap();
}

fn read(base: &Path, rel: &str) -> String {
    fs::read_to_string(data_path(base, rel)).unwrap()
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
fn check(kind: &str, path: &str, content: &str) -> Result<Value, Reason> {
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
        check("castAimGlobal", global, &cast_aim("pond", 3.2, 2.8)),
        Ok(json!({"x": 3.2, "y": 2.8}))
    );
    assert_eq!(
        check("castAimGlobal", global, r#"{"version": 1, "observer": "cast_reticle_v1", "x": 3.2}"#),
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
        assert_eq!(check("castAimGlobal", global, content), Err(reason), "{content}");
    }

    let local = "config/cast_aim_v2/local-pond-1280x720.json";
    assert_eq!(check("castAimLocal", local, LOCAL_TABLE), Ok(json!({"points": 2})));
    let point = r#"{"x": 1, "y": 2, "mouse_per_screen_px_x": 3, "mouse_per_screen_px_y": 3}"#;
    let one_point = format!(r#"{{"version": 1, "observer": "cast_reticle_v1", "points": [{point}]}}"#);
    assert_eq!(check("castAimLocal", local, &one_point), Err(Reason::NoCalibration));
    let off_screen = format!(
        r#"{{"version": 1, "observer": "cast_reticle_v1", "points": [{point}, {{"x": 1300, "y": 2, "mouse_per_screen_px_x": 3, "mouse_per_screen_px_y": 3}}]}}"#
    );
    assert_eq!(check("castAimLocal", local, &off_screen), Err(Reason::OutOfRange));

    let flick = "config/flick_calibration/pond-1280x720.json";
    assert_eq!(check("flickLegacy", flick, FLICK), Ok(json!({"x": 2.5})));
    assert_eq!(check("flickLegacy", flick, r#"{"version": 2, "x": 2.5}"#), Err(Reason::InvalidFormat));
    assert_eq!(check("flickLegacy", flick, r#"{"version": 2, "x": 12, "y": 2}"#), Err(Reason::OutOfRange));
    assert_eq!(check("flickLegacy", flick, r#"{"version": 1, "x": 2, "y": 2}"#), Err(Reason::UnsupportedVersion));

    let island = "cache/islands/abc_12345678/calibration.json";
    assert_eq!(
        check("islandMotion", island, ISLAND),
        Ok(json!({"walk": 58.2, "sprint": 82.6, "degPerMousePx": 0.10129, "dppMeasured": true}))
    );
    // A file of defaults would replace a measured one with nothing.
    assert_eq!(check("islandMotion", island, ISLAND_DEFAULTS), Err(Reason::NoCalibration));
    // Without `dpp_source`, a turn rate counts as measured only in a calibrated file.
    assert!(check("islandMotion", island, r#"{"deg_per_mouse_px": 0.1, "calibrated": true}"#).is_ok());
    assert_eq!(
        check("islandMotion", island, r#"{"deg_per_mouse_px": 0.1, "calibrated": false}"#),
        Err(Reason::NoCalibration)
    );
    // Online learning changes speeds without marking the file calibrated.
    assert!(check("islandMotion", island, r#"{"v_walk_px_s": 61.5, "calibrated": false}"#).is_ok());

    let profile = "cache/player_profile.json";
    assert_eq!(check("crossIslandPrior", profile, PROFILE), Ok(json!({"degPerMousePx": 0.10129})));
    assert_eq!(
        check("crossIslandPrior", profile, r#"{"self_player_name": "old"}"#),
        Err(Reason::NoCalibration)
    );
    assert_eq!(
        check("crossIslandPrior", profile, r#"{"deg_per_mouse_px": 0.5}"#),
        Err(Reason::OutOfRange)
    );
}

#[test]
fn scan_groups_candidates_by_target() {
    let old = TempDir::new("scan_old");
    let data = TempDir::new("scan_data");
    let base = old.path();
    put(base, "interface.json", "{}", 30);
    put(base, "config/cast_aim_v2/pond-1280x720.json", &cast_aim("pond", 3.2, 2.8), 2);
    put(base, "backup/config/cast_aim_v2/pond-1280x720.json", &cast_aim("pond", 3.0, 2.6), 9);
    put(base, "copy/cast_aim_v2/pond-1280x720.json", &cast_aim("pond", 3.2, 2.8), 5);
    put(base, "config/cast_aim_v2/local-pond-1280x720.json", LOCAL_TABLE, 2);
    put(base, "config/cast_aim_v2/coastal-1280x720.json", "{ broken", 2);
    put(base, "config/cast_aim_v2/notes.json", "{}", 2);
    put(base, "config/flick_calibration/pond-1280x720.json", FLICK, 40);
    put(base, "cache/islands/abc_12345678/calibration.json", ISLAND, 3);
    put(base, "cache/islands/def_87654321/calibration.json", ISLAND_DEFAULTS, 3);
    put(base, "cache/islands/fed_00000000/calibration.json", ISLAND, 3);
    put(base, "cache/player_profile.json", PROFILE, 3);
    put(base, "stray/pond-1280x720.json", &cast_aim("pond", 3.2, 2.8), 1);
    // An install's own runtime folders are not scanned.
    put(base, "python/config/cast_aim_v2/pond-1920x1080.json", &cast_aim("pond", 1.0, 1.0), 1);

    // The new install already has some calibration.
    put(data.path(), "config/cast_aim_v2/pond-1280x720.json", &cast_aim("pond", 4.0, 4.0), 20);
    put(data.path(), "config/flick_calibration/pond-1280x720.json", FLICK, 1);
    put(data.path(), "cache/islands/abc_12345678/pano_meta.json", "{}", 1);
    put(data.path(), "cache/islands/abc_12345678/calibration.json", r#"{"v_walk_px_s": 60.0}"#, 1);
    put(data.path(), "cache/player_profile.json", r#"{"self_player_name": "new"}"#, 1);

    let report = scan_at(data.path(), &old.root()).unwrap();
    assert!(!report.inside_data_dir && !report.truncated);
    let targets: Vec<(&str, &str)> = report
        .groups
        .iter()
        .map(|group| (group.kind, group.target.as_str()))
        .collect();
    assert_eq!(
        targets,
        [
            ("castAimGlobal", "config/cast_aim_v2/pond-1280x720.json"),
            ("castAimLocal", "config/cast_aim_v2/local-pond-1280x720.json"),
            ("flickLegacy", "config/flick_calibration/pond-1280x720.json"),
            ("islandMotion", "cache/islands/abc_12345678/calibration.json"),
            ("crossIslandPrior", "cache/player_profile.json"),
        ]
    );

    // Two contents, newest first; the identical copy folds into the newer one.
    let global = &report.groups[0];
    let sources: Vec<&str> = global.candidates.iter().map(|c| c.source.as_str()).collect();
    assert_eq!(
        sources,
        ["config/cast_aim_v2/pond-1280x720.json", "backup/config/cast_aim_v2/pond-1280x720.json"]
    );
    assert_eq!(global.candidates[0].copies, ["copy/cast_aim_v2/pond-1280x720.json"]);
    assert_eq!(global.candidates[0].status, Status::Overwrite);
    assert_eq!(global.params.get("mode").map(String::as_str), Some("pond"));
    assert!(global.selected);

    assert_eq!(report.groups[1].candidates[0].status, Status::New);
    assert!(report.groups[1].selected);
    // Nothing to do when the file is already there.
    assert_eq!(report.groups[2].candidates[0].status, Status::Identical);
    assert!(!report.groups[2].selected);
    // A newer current file is never replaced by default.
    let island = &report.groups[3];
    assert_eq!(island.candidates[0].status, Status::Overwrite);
    assert!(island.candidates[0].older_than_existing && !island.selected);
    // The current profile holds no calibration, so its age does not matter.
    assert_eq!(report.groups[4].candidates[0].status, Status::Merge);
    assert!(report.groups[4].selected);

    let rejected: Vec<(&str, Reason)> = report
        .rejected
        .iter()
        .map(|file| (file.source.as_str(), file.reason))
        .collect();
    assert_eq!(
        rejected,
        [
            ("cache/islands/def_87654321/calibration.json", Reason::NoCalibration),
            // The new install has no map of this island, so its calibration would be ignored.
            ("cache/islands/fed_00000000/calibration.json", Reason::CompanionMissing),
            ("config/cast_aim_v2/coastal-1280x720.json", Reason::InvalidJson),
            ("config/cast_aim_v2/notes.json", Reason::UnknownName),
            ("stray/pond-1280x720.json", Reason::UnknownLocation),
        ]
    );
    assert_eq!(
        report.rejected[1].detail.as_deref(),
        Some("cache/islands/fed_00000000/pano_meta.json")
    );
}

#[test]
fn scanning_the_current_install_leaves_out_files_in_use_and_backups() {
    let data = TempDir::new("self");
    put(data.path(), "config/cast_aim_v2/pond-1280x720.json", &cast_aim("pond", 3.2, 2.8), 1);
    put(
        data.path(),
        "config/calibration_backups/20261201-080000/config/cast_aim_v2/pond-1280x720.json",
        &cast_aim("pond", 3.0, 3.0),
        10,
    );
    let report = scan_at(data.path(), &data.root()).unwrap();
    assert!(report.inside_data_dir);
    assert!(report.groups.is_empty() && report.rejected.is_empty());
}

fn item(group: &TargetGroup) -> ImportItem {
    let candidate = &group.candidates[0];
    ImportItem {
        source: candidate.source.clone(),
        sha256: candidate.sha256.clone(),
        target: group.target.clone(),
        existing_sha256: group.existing.as_ref().map(|existing| existing.sha256.clone()),
    }
}

fn request(root: String, report: &ScanReport) -> ImportRequest {
    ImportRequest {
        root,
        items: report.groups.iter().map(item).collect(),
        confirmed: true,
    }
}

#[test]
fn import_backs_up_writes_and_merges() {
    let old = TempDir::new("import_old");
    let data = TempDir::new("import_data");
    let global = "config/cast_aim_v2/pond-1280x720.json";
    let island = "cache/islands/abc_12345678/calibration.json";
    let profile = "cache/player_profile.json";
    put(old.path(), global, &format!("\u{feff}{}", cast_aim("pond", 3.2, 2.8)), 2);
    put(old.path(), island, ISLAND, 3);
    put(old.path(), profile, PROFILE, 3);
    let previous = cast_aim("pond", 4.0, 4.0);
    put(data.path(), global, &previous, 20);
    put(data.path(), "cache/islands/abc_12345678/pano_meta.json", "{}", 1);
    put(data.path(), profile, r#"{"self_player_name": "new", "updated_at": "2026-12-01T08:00:00"}"#, 1);

    let report = scan_at(data.path(), &old.root()).unwrap();
    let time = chrono::Local.with_ymd_and_hms(2026, 12, 17, 9, 30, 0).unwrap();
    let result = import_at(data.path(), &request(old.root(), &report), time, &write_file).unwrap();

    let backup = "config/calibration_backups/20261217-093000";
    assert_eq!(result.backup_dir.as_deref(), Some(backup));
    let imported: Vec<(&str, Status)> = result
        .imported
        .iter()
        .map(|file| (file.target.as_str(), file.status))
        .collect();
    assert_eq!(
        imported,
        [(global, Status::Overwrite), (island, Status::New), (profile, Status::Merge)]
    );
    assert_eq!(result.imported[0].backup, Some(format!("{backup}/{global}")));
    assert_eq!(result.imported[1].backup, None);
    // Without the BOM, the agent's plain UTF-8 read accepts the file.
    assert_eq!(read(data.path(), global), cast_aim("pond", 3.2, 2.8));
    assert_eq!(read(data.path(), &format!("{backup}/{global}")), previous);
    assert_eq!(read(data.path(), island), ISLAND);
    // The merge brings the turn rate and keeps the new install's other entries.
    let merged: Value = serde_json::from_str(&read(data.path(), profile)).unwrap();
    assert_eq!(
        merged,
        json!({
            "self_player_name": "new",
            "updated_at": "2026-12-01T08:00:00",
            "deg_per_mouse_px": 0.10129,
            "deg_per_mouse_px_updated_at": "2026-11-01T10:00:00",
        })
    );

    // Picking the backup folder restores the replaced calibration.
    let restore_root = data_path(data.path(), backup);
    let again = scan_at(data.path(), restore_root.to_str().unwrap()).unwrap();
    assert!(again.inside_data_dir);
    assert_eq!(again.groups.len(), 1);
    assert_eq!(again.groups[0].target, global);
    assert_eq!(again.groups[0].candidates[0].status, Status::Overwrite);
}

#[test]
fn island_calibration_needs_the_island_map() {
    let old = TempDir::new("map_old");
    let data = TempDir::new("map_data");
    let island = "cache/islands/abc_12345678/calibration.json";
    let map = "cache/islands/abc_12345678/pano_meta.json";
    put(old.path(), island, ISLAND, 3);
    put(old.path(), map, "{}", 3);
    put(data.path(), map, "{}", 1);
    let report = scan_at(data.path(), &old.root()).unwrap();
    // The map itself is not calibration and is never offered.
    assert_eq!(report.groups.len(), 1);
    assert!(report.rejected.is_empty());

    // The map went away after the preview.
    fs::remove_file(data_path(data.path(), map)).unwrap();
    let error = import_at(data.path(), &request(old.root(), &report), chrono::Local::now(), &write_file)
        .unwrap_err();
    assert_eq!(error, format!("CALIBRATION_IMPORT_INVALID: {island}: {map} missing"));
    assert!(!data_path(data.path(), island).exists());
}

#[test]
fn import_refuses_a_preview_that_is_out_of_date() {
    let old = TempDir::new("stale_old");
    let data = TempDir::new("stale_data");
    let global = "config/cast_aim_v2/pond-1280x720.json";
    let flick = "config/flick_calibration/pond-1280x720.json";
    put(old.path(), global, &cast_aim("pond", 3.2, 2.8), 2);
    put(old.path(), flick, FLICK, 2);
    let report = scan_at(data.path(), &old.root()).unwrap();
    let now = chrono::Local::now();

    // A current file appeared after the preview.
    put(data.path(), flick, r#"{"version": 2, "x": 3, "y": 3}"#, 0);
    let error = import_at(data.path(), &request(old.root(), &report), now, &write_file).unwrap_err();
    assert_eq!(error, format!("CALIBRATION_IMPORT_STALE: {flick}"));
    // Every file is checked before the first is written.
    assert!(!data_path(data.path(), global).exists());
    fs::remove_file(data_path(data.path(), flick)).unwrap();

    // The source changed after the preview.
    put(old.path(), global, &cast_aim("pond", 5.0, 5.0), 0);
    let error = import_at(data.path(), &request(old.root(), &report), now, &write_file).unwrap_err();
    assert_eq!(error, format!("CALIBRATION_IMPORT_STALE: {global}"));
    put(old.path(), global, &cast_aim("pond", 3.2, 2.8), 2);

    // A source must stay inside the picked folder, match its target and come once.
    let mut escaping = request(old.root(), &report);
    escaping.items[0].source = format!("../outside/{global}");
    let mut moved = request(old.root(), &report);
    moved.items[1].target = "config/flick_calibration/coastal-1280x720.json".into();
    let mut twice = request(old.root(), &report);
    twice.items.push(item(&report.groups[0]));
    for request in [escaping, moved, twice] {
        let error = import_at(data.path(), &request, now, &write_file).unwrap_err();
        assert!(error.starts_with("CALIBRATION_IMPORT_INVALID"), "{error}");
    }
    assert!(!data_path(data.path(), global).exists());
    assert!(!data_path(data.path(), flick).exists());

    // The checked preview still imports.
    import_at(data.path(), &request(old.root(), &report), now, &write_file).unwrap();
    assert_eq!(read(data.path(), flick), FLICK);
}

#[test]
fn a_failed_write_restores_every_file() {
    let old = TempDir::new("rollback_old");
    let data = TempDir::new("rollback_data");
    let global = "config/cast_aim_v2/pond-1280x720.json";
    let local = "config/cast_aim_v2/local-pond-1280x720.json";
    let profile = "cache/player_profile.json";
    put(old.path(), global, &cast_aim("pond", 3.2, 2.8), 2);
    put(old.path(), local, LOCAL_TABLE, 2);
    put(old.path(), profile, PROFILE, 2);
    let previous = cast_aim("pond", 4.0, 4.0);
    put(data.path(), global, &previous, 20);

    let report = scan_at(data.path(), &old.root()).unwrap();
    let failing = |path: &Path, bytes: &[u8]| -> io::Result<()> {
        if path.ends_with("cache/player_profile.json") {
            return Err(io::Error::other("disk full"));
        }
        write_file(path, bytes)
    };
    let error = import_at(data.path(), &request(old.root(), &report), chrono::Local::now(), &failing)
        .unwrap_err();
    assert!(error.starts_with(&format!("CALIBRATION_IMPORT_WRITE_FAILED: {profile}")), "{error}");
    assert_eq!(read(data.path(), global), previous);
    assert!(!data_path(data.path(), local).exists());
    assert!(!data_path(data.path(), profile).exists());
}

#[test]
fn layout_lists_each_kind_with_what_is_present() {
    let data = TempDir::new("layout");
    put(data.path(), "config/cast_aim_v2/pond-1280x720.json", "{}", 0);
    put(data.path(), "config/cast_aim_v2/local-pond-1280x720.json", "{}", 0);
    put(data.path(), "cache/islands/abc_12345678/calibration.json", "{}", 0);
    put(data.path(), "cache/islands/def_87654321/pano_meta.json", "{}", 0);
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
    assert_eq!(layout.backup_dir, BACKUP_DIR);
}
