//! Check the calibration files in the current data directory.
//!
//! Updating by extracting a new archive leaves calibration behind in the old folder, and
//! the user copies it over by hand. The settings page shows where each kind of file
//! belongs and checks what is there now: whether the agent uses each file and, if not,
//! why. The check reads only the calibration folders of the [`registry`] in the data
//! directory. It never writes, and it takes no path from the caller.

mod registry;
#[cfg(test)]
mod tests;

use registry::{Captures, Kind, Placement, Reject};
use serde::Serialize;
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

pub use registry::Reason;

/// Calibration files are a few kilobytes; anything far larger is something else.
const MAX_FILE_BYTES: u64 = 1024 * 1024;
/// Folder levels looked at below a file's own place, so a copy one folder too deep is
/// reported instead of silently ignored.
const EXTRA_DEPTH: usize = 1;
const MAX_ENTRIES: usize = 50_000;
const MAX_FILES: usize = 2_000;
const BOM: &[u8] = b"\xEF\xBB\xBF";

/// Where this version keeps each kind of calibration.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CalibrationLayout {
    pub kinds: Vec<KindLayout>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct KindLayout {
    pub kind: &'static str,
    /// Path under the data directory; `{slot}` stands for a mode, size or island id.
    pub pattern: &'static str,
    /// The folder that holds these files.
    pub dir: String,
    /// The deepest part of `dir` that exists now; empty for the data directory.
    pub open_dir: String,
    /// Files of this kind in the data directory now, judged by name.
    pub present: usize,
}

/// The calibration files in the data directory, each with its verdict.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CheckReport {
    pub files: Vec<CheckedFile>,
    /// The check stopped at its limit; later files are not listed.
    pub truncated: bool,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CheckedFile {
    /// Path under the data directory, with `/` separators.
    pub path: String,
    pub kind: Option<&'static str>,
    /// Mode, size or island id, read from the path.
    pub params: BTreeMap<&'static str, String>,
    pub status: Status,
    pub reason: Option<Reason>,
    /// The value or path that shows the reason.
    pub detail: Option<String>,
    /// Where a misplaced file belongs, when its name tells.
    pub expected: Option<String>,
    /// The values the page shows, for a file whose content is valid.
    pub summary: Option<Value>,
    /// Milliseconds since the Unix epoch.
    pub modified: Option<u64>,
}

/// What the agent does with a file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum Status {
    /// It uses the file.
    Valid,
    /// It reads the file, which holds default values only.
    Default,
    /// It ignores the file; `reason` says why.
    Invalid,
}

/// Where calibration lives in the current data directory.
pub async fn layout() -> Result<CalibrationLayout, String> {
    let data_dir = maapetit_storage::get_app_data_dir()?;
    tokio::task::spawn_blocking(move || layout_at(&data_dir))
        .await
        .map_err(|e| e.to_string())
}

/// Check every calibration file in the current data directory.
pub async fn check() -> Result<CheckReport, String> {
    let data_dir = maapetit_storage::get_app_data_dir()?;
    tokio::task::spawn_blocking(move || check_at(&data_dir))
        .await
        .map_err(|e| e.to_string())
}

pub(crate) fn layout_at(data_dir: &Path) -> CalibrationLayout {
    let kinds = registry::kinds()
        .iter()
        .map(|kind| {
            let dir = kind.dir();
            KindLayout {
                kind: kind.rule.kind,
                pattern: kind.rule.target,
                open_dir: deepest_existing(data_dir, &dir),
                present: kind.count_in(data_dir),
                dir,
            }
        })
        .collect();
    CalibrationLayout { kinds }
}

fn deepest_existing(data_dir: &Path, dir: &str) -> String {
    let mut path = data_dir.to_path_buf();
    let mut existing = Vec::new();
    for part in dir.split('/').filter(|part| !part.is_empty()) {
        path.push(part);
        if !path.is_dir() {
            break;
        }
        existing.push(part);
    }
    existing.join("/")
}

pub(crate) fn check_at(data_dir: &Path) -> CheckReport {
    let mut walk = Walk {
        entries: 0,
        truncated: false,
        found: Vec::new(),
    };
    for (dir, depth) in folders() {
        let mut rel: Vec<String> = dir.split('/').map(str::to_owned).collect();
        let base = rel.len();
        walk.visit(&data_path(data_dir, &dir), &mut rel, base, depth + EXTRA_DEPTH);
    }
    for kind in registry::kinds().iter().filter(|kind| kind.is_fixed()) {
        let target = kind.rule.target;
        let path = data_path(data_dir, target);
        if fs::symlink_metadata(&path).is_ok_and(|metadata| metadata.is_file()) {
            let rel: Vec<String> = target.split('/').map(str::to_owned).collect();
            let base = rel.len() - 1;
            walk.consider(&rel, base, path);
        }
    }
    let truncated = walk.truncated || walk.found.len() > MAX_FILES;
    let files = walk
        .found
        .into_iter()
        .take(MAX_FILES)
        .map(|found| check_file(data_dir, found))
        .collect();
    CheckReport { files, truncated }
}

/// Folders that hold files of a patterned kind, each with how deep its files sit.
fn folders() -> Vec<(String, usize)> {
    let mut folders: Vec<(String, usize)> = Vec::new();
    for kind in registry::kinds().iter().filter(|kind| !kind.is_fixed()) {
        let (dir, depth) = (kind.dir(), kind.depth());
        match folders.iter_mut().find(|(known, _)| *known == dir) {
            Some((_, known)) => *known = (*known).max(depth),
            None => folders.push((dir, depth)),
        }
    }
    folders
}

struct Walk {
    entries: usize,
    truncated: bool,
    found: Vec<Found>,
}

/// A file in a calibration folder that may be calibration.
struct Found {
    /// Components under the data directory, the file name last.
    rel: Vec<String>,
    /// How many leading components name the calibration folder it was found in.
    base: usize,
    path: PathBuf,
    placement: Placement,
}

impl Walk {
    /// Look at `dir` and, while `depth` allows, its subfolders.
    fn visit(&mut self, dir: &Path, rel: &mut Vec<String>, base: usize, depth: usize) {
        let Ok(read) = fs::read_dir(dir) else {
            return;
        };
        let mut entries = Vec::new();
        for entry in read.flatten() {
            self.entries += 1;
            if self.entries > MAX_ENTRIES {
                self.truncated = true;
                return;
            }
            entries.push(entry);
        }
        entries.sort_by_key(fs::DirEntry::file_name);
        for entry in entries {
            // Links and junctions are neither files nor folders here, so they are skipped.
            let Ok(file_type) = entry.file_type() else {
                continue;
            };
            let name = entry.file_name();
            let Some(name) = name.to_str() else {
                continue;
            };
            rel.push(name.to_owned());
            if file_type.is_dir() && depth > 1 {
                self.visit(&entry.path(), rel, base, depth - 1);
            } else if file_type.is_file() {
                self.consider(rel, base, entry.path());
            }
            rel.pop();
        }
    }

    fn consider(&mut self, rel: &[String], base: usize, path: PathBuf) {
        let components: Vec<&str> = rel.iter().map(String::as_str).collect();
        let placement = registry::place(&components);
        if !matches!(placement, Placement::Unrelated) {
            self.found.push(Found {
                rel: rel.to_vec(),
                base,
                path,
                placement,
            });
        }
    }
}

fn check_file(data_dir: &Path, found: Found) -> CheckedFile {
    let mut file = CheckedFile {
        path: found.rel.join("/"),
        kind: None,
        params: BTreeMap::new(),
        status: Status::Invalid,
        reason: None,
        detail: None,
        expected: None,
        summary: None,
        modified: modified_ms(&found.path),
    };
    match found.placement {
        Placement::Unrelated => {}
        Placement::Unplaced { reason, kind } => {
            file.kind = kind.map(|kind| kind.rule.kind);
            file.reason = Some(reason);
            if reason == Reason::UnknownLocation {
                let by_name = || {
                    let kind = kind?;
                    Some((kind, kind.target_for_name(found.rel.last()?)?))
                };
                if let Some((kind, target)) = nearest_place(&found.rel, found.base).or_else(by_name)
                {
                    file.kind = Some(kind.rule.kind);
                    file.reason = Some(Reason::Misplaced);
                    file.expected = Some(target);
                }
            }
        }
        Placement::Known {
            kind,
            captures,
            target,
        } => {
            file.kind = Some(kind.rule.kind);
            if !same_place(&target, &file.path) {
                file.reason = Some(Reason::Misplaced);
                file.expected = Some(target);
            } else {
                match read_checked(kind, &captures, &found.path) {
                    Ok(summary) => {
                        file.summary = Some(summary);
                        match kind.missing_companion(data_dir, &target) {
                            Some(missing) => {
                                file.reason = Some(Reason::CompanionMissing);
                                file.detail = Some(missing);
                            }
                            None => file.status = Status::Valid,
                        }
                    }
                    Err(reject) => {
                        if reject.reason == Reason::NoCalibration {
                            file.status = Status::Default;
                        }
                        file.reason = Some(reject.reason);
                        file.detail = reject.detail;
                    }
                }
            }
            file.params = captures;
        }
    }
    file
}

/// Where a file found below its calibration folder belongs: the nearest folder up its
/// path that makes it a known file, keeping the folders above.
fn nearest_place(rel: &[String], base: usize) -> Option<(&'static Kind, String)> {
    let (name, folders) = rel.split_last()?;
    (base..folders.len()).rev().find_map(|keep| {
        let mut candidate: Vec<&str> = folders[..keep].iter().map(String::as_str).collect();
        candidate.push(name);
        match registry::place(&candidate) {
            Placement::Known { kind, target, .. } => Some((kind, target)),
            _ => None,
        }
    })
}

/// Whether the agent opens `actual` when it asks for `target`.
fn same_place(target: &str, actual: &str) -> bool {
    if cfg!(any(windows, target_os = "macos")) {
        target.eq_ignore_ascii_case(actual)
    } else {
        target == actual
    }
}

/// Read a file the way the agent does and return the values the page shows.
fn read_checked(kind: &Kind, captures: &Captures, path: &Path) -> Result<Value, Reject> {
    let size = fs::metadata(path)
        .map_err(|e| Reject::new(Reason::Unreadable, e.to_string()))?
        .len();
    if size > MAX_FILE_BYTES {
        return Err(Reject::new(Reason::TooLarge, format!("{size} bytes")));
    }
    let bytes = fs::read(path).map_err(|e| Reject::new(Reason::Unreadable, e.to_string()))?;
    let content = match bytes.strip_prefix(BOM) {
        Some(_) if !kind.rule.accepts_bom => {
            return Err(Reject::new(Reason::ByteOrderMark, "UTF-8 BOM"));
        }
        Some(rest) => rest,
        None => &bytes[..],
    };
    let value: Value = serde_json::from_slice(content)
        .map_err(|e| Reject::new(Reason::InvalidJson, e.to_string()))?;
    kind.validate(captures, &value)
        .map(|accepted| accepted.summary)
}

fn modified_ms(path: &Path) -> Option<u64> {
    let modified = fs::metadata(path).ok()?.modified().ok()?;
    let age = modified.duration_since(UNIX_EPOCH).ok()?;
    u64::try_from(age.as_millis()).ok()
}

fn data_path(base: &Path, rel: &str) -> PathBuf {
    rel.split('/').fold(base.to_path_buf(), |path, part| path.join(part))
}
