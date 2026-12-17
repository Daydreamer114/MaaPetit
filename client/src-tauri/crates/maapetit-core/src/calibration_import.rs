//! Import calibration from an old install or a backup into the current data directory.
//!
//! Updating by extracting a new archive leaves calibration behind in the old folder. The
//! user picks that folder; the scan finds the calibration files the [`registry`] knows,
//! by name and by the folders around them, checks each one and groups them by the file
//! they would become. The import writes only what the user confirmed, backs up every
//! file it replaces, reads the result back and restores everything if a step fails. It
//! checks each file again first, so it never imports anything the preview did not show.

mod registry;
#[cfg(test)]
mod tests;

use maapetit_maa::MaaState;
use registry::{Apply, Captures, Kind, Placement, Reject};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::time::UNIX_EPOCH;

pub use registry::Reason;

/// Replaced files are kept here under their own relative path, so the backup folder
/// can itself be picked as an import source to restore them.
pub const BACKUP_DIR: &str = "config/calibration_backups";

/// Calibration files are a few kilobytes; anything far larger is something else.
const MAX_FILE_BYTES: u64 = 1024 * 1024;
const MAX_DEPTH: usize = 12;
const MAX_ENTRIES: usize = 200_000;
const MAX_FOUND: usize = 2_000;
/// Folders that never hold calibration and can be large.
const SKIPPED_DIRS: &[&str] = &[
    ".git",
    "__pycache__",
    "debug_exports",
    "ebwebview",
    "maafw",
    "node_modules",
    "webview2_runtime",
    "webview_data",
];
/// Folders of an install, next to its `interface.json`, that never hold calibration.
const SKIPPED_INSTALL_DIRS: &[&str] = &["debug", "logs", "python", "resource"];

// Errors are `CODE` or `CODE: detail`; the page shows a message per code.
const BUSY: &str = "CALIBRATION_IMPORT_BUSY";
const UNCONFIRMED: &str = "CALIBRATION_IMPORT_UNCONFIRMED";
const SOURCE_MISSING: &str = "CALIBRATION_IMPORT_SOURCE_MISSING";
const INVALID: &str = "CALIBRATION_IMPORT_INVALID";
const STALE: &str = "CALIBRATION_IMPORT_STALE";
const TARGET_UNREADABLE: &str = "CALIBRATION_IMPORT_TARGET_UNREADABLE";
const BACKUP_FAILED: &str = "CALIBRATION_IMPORT_BACKUP_FAILED";
const WRITE_FAILED: &str = "CALIBRATION_IMPORT_WRITE_FAILED";
const VERIFY_FAILED: &str = "CALIBRATION_IMPORT_VERIFY_FAILED";
const ROLLBACK_FAILED: &str = "CALIBRATION_IMPORT_ROLLBACK_FAILED";

fn failure(code: &str, detail: impl std::fmt::Display) -> String {
    format!("{code}: {detail}")
}

/// Where this version keeps each kind of calibration.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CalibrationLayout {
    pub kinds: Vec<KindLayout>,
    pub backup_dir: &'static str,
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
    /// Files of this kind in the data directory now.
    pub present: usize,
}

/// What a folder holds, grouped by the file each would become.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ScanReport {
    pub root: String,
    /// The folder is the current data directory or inside it, so files in use are left out.
    pub inside_data_dir: bool,
    /// The scan stopped at its limit; a smaller folder may find more.
    pub truncated: bool,
    pub groups: Vec<TargetGroup>,
    pub rejected: Vec<RejectedFile>,
}

/// The files that would become one target.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TargetGroup {
    pub kind: &'static str,
    pub target: String,
    pub params: BTreeMap<&'static str, String>,
    pub existing: Option<ExistingFile>,
    /// Newest first; the first is the default choice.
    pub candidates: Vec<Candidate>,
    /// Whether the first candidate is selected by default. It is not when it would
    /// change nothing, or when the current file is newer.
    pub selected: bool,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ExistingFile {
    pub sha256: String,
    /// Milliseconds since the Unix epoch.
    pub modified: Option<u64>,
    /// `None` when the current file holds no valid calibration.
    pub summary: Option<Value>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Candidate {
    /// Path under the scanned folder, with `/` separators.
    pub source: String,
    /// Other paths with the same content.
    pub copies: Vec<String>,
    pub sha256: String,
    pub modified: Option<u64>,
    pub summary: Value,
    pub status: Status,
    /// The current file changed after this one.
    pub older_than_existing: bool,
    #[serde(skip)]
    completeness: u32,
}

/// What importing a candidate does to its target.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum Status {
    New,
    Overwrite,
    Merge,
    Identical,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RejectedFile {
    pub source: String,
    pub kind: Option<&'static str>,
    pub target: Option<String>,
    pub reason: Reason,
    pub detail: Option<String>,
}

/// The candidates the user confirmed, with the hashes the preview showed.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ImportRequest {
    pub root: String,
    pub items: Vec<ImportItem>,
    #[serde(default)]
    pub confirmed: bool,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ImportItem {
    pub source: String,
    pub sha256: String,
    pub target: String,
    /// The current file's hash in the preview; `None` when there was none.
    pub existing_sha256: Option<String>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ImportReport {
    pub imported: Vec<ImportedFile>,
    /// Holds every replaced file, relative to the data directory.
    pub backup_dir: Option<String>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ImportedFile {
    pub kind: &'static str,
    pub target: String,
    pub status: Status,
    /// The replaced file, relative to the data directory.
    pub backup: Option<String>,
}

/// Where calibration lives in the current data directory.
pub async fn layout() -> Result<CalibrationLayout, String> {
    let data_dir = maapetit_storage::get_app_data_dir()?;
    tokio::task::spawn_blocking(move || layout_at(&data_dir))
        .await
        .map_err(|e| e.to_string())
}

/// Find calibration in `root`, a folder the user picked on this host.
pub async fn scan(root: String) -> Result<ScanReport, String> {
    let data_dir = maapetit_storage::get_app_data_dir()?;
    tokio::task::spawn_blocking(move || scan_at(&data_dir, &root))
        .await
        .map_err(|e| e.to_string())?
}

/// Import the confirmed files while no task runs or starts.
pub async fn import(state: Arc<MaaState>, request: ImportRequest) -> Result<ImportReport, String> {
    if !request.confirmed {
        return Err(UNCONFIRMED.to_owned());
    }
    let data_dir = maapetit_storage::get_app_data_dir()?;
    tokio::task::spawn_blocking(move || {
        maapetit_maa::while_idle(&state, || {
            import_at(&data_dir, &request, chrono::Local::now(), &write_file)
        })?
        .unwrap_or_else(|| Err(BUSY.to_owned()))
    })
    .await
    .map_err(|e| e.to_string())?
}

fn write_file(path: &Path, bytes: &[u8]) -> io::Result<()> {
    maapetit_storage::write_atomic(path, bytes)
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
    CalibrationLayout {
        kinds,
        backup_dir: BACKUP_DIR,
    }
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

/// The readable files found for one target.
struct Sources {
    kind: &'static Kind,
    captures: Captures,
    files: Vec<(String, SourceFile)>,
}

pub(crate) fn scan_at(data_dir: &Path, root: &str) -> Result<ScanReport, String> {
    let root_path = source_root(root)?;
    let canonical_root = fs::canonicalize(&root_path).map_err(|e| failure(SOURCE_MISSING, e))?;
    let inside_data_dir =
        fs::canonicalize(data_dir).is_ok_and(|data_dir| canonical_root.starts_with(data_dir));
    // Earlier backups only show up when the user picks one.
    let backups = fs::canonicalize(data_path(data_dir, BACKUP_DIR))
        .ok()
        .filter(|backups| !canonical_root.starts_with(backups));
    let mut walk = Walk {
        base: base_components(&root_path),
        backups,
        entries: 0,
        truncated: false,
        found: Vec::new(),
    };
    walk.visit(&root_path, &mut Vec::new(), 0);

    let mut rejected = Vec::new();
    let mut found: BTreeMap<(usize, String), Sources> = BTreeMap::new();
    for file in walk.found {
        let source = file.rel.join("/");
        match file.placement {
            Placement::Unrelated => {}
            Placement::Unplaced { reason, kind } => rejected.push(RejectedFile {
                source,
                kind: kind.map(|kind| kind.rule.kind),
                target: None,
                reason,
                detail: None,
            }),
            Placement::Known {
                kind,
                captures,
                target,
            } => {
                // A file the current install uses is not a candidate for itself.
                if same_file(&file.path, &data_path(data_dir, &target)) {
                    continue;
                }
                let read = read_limited(&file.path)
                    .and_then(|(bytes, modified)| source_file(kind, &captures, bytes, modified))
                    .and_then(|read| match kind.missing_companion(data_dir, &target) {
                        Some(missing) => Err(Reject::new(Reason::CompanionMissing, missing)),
                        None => Ok(read),
                    });
                match read {
                    Ok(read) => found
                        .entry((kind_order(kind), target))
                        .or_insert_with(|| Sources {
                            kind,
                            captures,
                            files: Vec::new(),
                        })
                        .files
                        .push((source, read)),
                    Err(reject) => rejected.push(RejectedFile {
                        source,
                        kind: Some(kind.rule.kind),
                        target: Some(target),
                        reason: reject.reason,
                        detail: reject.detail,
                    }),
                }
            }
        }
    }

    let mut groups = Vec::new();
    for (
        (_, target),
        Sources {
            kind,
            captures,
            files,
        },
    ) in found
    {
        let path = data_path(data_dir, &target);
        match read_existing(kind, &captures, &path) {
            Ok(existing) => groups.push(group(kind, &captures, target, existing, files)),
            // Without reading the current file there is no backup to make.
            Err(detail) => rejected.extend(files.into_iter().map(|(source, _)| RejectedFile {
                source,
                kind: Some(kind.rule.kind),
                target: Some(target.clone()),
                reason: Reason::TargetUnreadable,
                detail: Some(detail.clone()),
            })),
        }
    }
    rejected.sort_by(|a, b| a.source.cmp(&b.source));
    Ok(ScanReport {
        root: root_path.display().to_string(),
        inside_data_dir,
        truncated: walk.truncated,
        groups,
        rejected,
    })
}

fn kind_order(kind: &Kind) -> usize {
    registry::kinds()
        .iter()
        .position(|known| std::ptr::eq(known, kind))
        .unwrap_or(usize::MAX)
}

/// One candidate per content; the newest copy names it.
fn group(
    kind: &'static Kind,
    captures: &Captures,
    target: String,
    existing: Option<Existing>,
    files: Vec<(String, SourceFile)>,
) -> TargetGroup {
    let mut by_content: BTreeMap<String, (String, SourceFile, Vec<String>)> = BTreeMap::new();
    for (source, file) in files {
        match by_content.entry(file.sha256.clone()) {
            Entry::Vacant(slot) => {
                slot.insert((source, file, Vec::new()));
            }
            Entry::Occupied(mut slot) => {
                let (name, kept, copies) = slot.get_mut();
                if file.modified > kept.modified {
                    copies.push(std::mem::replace(name, source));
                    *kept = file;
                } else {
                    copies.push(source);
                }
            }
        }
    }
    let mut candidates: Vec<Candidate> = by_content
        .into_values()
        .map(|(source, file, mut copies)| {
            copies.sort();
            let status = plan(kind, &file, existing.as_ref()).status;
            let older_than_existing = existing.as_ref().is_some_and(|existing| {
                existing.summary.is_some() && existing.modified > file.modified
            });
            Candidate {
                source,
                copies,
                sha256: file.sha256,
                modified: file.modified,
                summary: file.accepted_summary,
                status,
                older_than_existing,
                completeness: file.completeness,
            }
        })
        .collect();
    candidates.sort_by(|a, b| {
        b.modified
            .cmp(&a.modified)
            .then(b.completeness.cmp(&a.completeness))
            .then_with(|| a.source.cmp(&b.source))
    });
    let selected = candidates
        .first()
        .is_some_and(|first| first.status != Status::Identical && !first.older_than_existing);
    TargetGroup {
        kind: kind.rule.kind,
        target,
        params: captures.iter().map(|(slot, value)| (*slot, value.clone())).collect(),
        existing: existing.map(|existing| ExistingFile {
            sha256: existing.sha256,
            modified: existing.modified,
            summary: existing.summary,
        }),
        candidates,
        selected,
    }
}

/// Visits a folder tree without following links, bounded in depth and size.
struct Walk {
    base: Vec<String>,
    backups: Option<PathBuf>,
    entries: usize,
    truncated: bool,
    found: Vec<Found>,
}

/// A file that may be calibration.
struct Found {
    rel: Vec<String>,
    path: PathBuf,
    placement: Placement,
}

impl Walk {
    fn visit(&mut self, dir: &Path, rel: &mut Vec<String>, depth: usize) {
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
        let install = dir.join("interface.json").is_file();
        for entry in entries {
            if self.truncated {
                return;
            }
            // Links and junctions are neither files nor folders here, so they are skipped.
            let Ok(file_type) = entry.file_type() else {
                continue;
            };
            let name = entry.file_name();
            let Some(name) = name.to_str() else {
                continue;
            };
            if file_type.is_dir() {
                if depth < MAX_DEPTH && !self.skipped(install, name, &entry.path()) {
                    rel.push(name.to_owned());
                    self.visit(&entry.path(), rel, depth + 1);
                    rel.pop();
                }
            } else if file_type.is_file() {
                self.consider(rel, name, entry.path());
            }
        }
    }

    fn skipped(&self, install: bool, name: &str, path: &Path) -> bool {
        let lower = name.to_ascii_lowercase();
        SKIPPED_DIRS.contains(&lower.as_str())
            || (install && SKIPPED_INSTALL_DIRS.contains(&lower.as_str()))
            || (lower == "calibration_backups"
                && self.backups.as_ref().is_some_and(|backups| {
                    fs::canonicalize(path).is_ok_and(|path| &path == backups)
                }))
    }

    fn consider(&mut self, rel: &[String], name: &str, path: PathBuf) {
        let placement = {
            let components: Vec<&str> = self
                .base
                .iter()
                .chain(rel)
                .map(String::as_str)
                .chain(std::iter::once(name))
                .collect();
            registry::place(&components)
        };
        if matches!(placement, Placement::Unrelated) {
            return;
        }
        if self.found.len() >= MAX_FOUND {
            self.truncated = true;
            return;
        }
        let mut file_rel = rel.to_vec();
        file_rel.push(name.to_owned());
        self.found.push(Found {
            rel: file_rel,
            path,
            placement,
        });
    }
}

/// A valid calibration file from the picked folder.
struct SourceFile {
    bytes: Vec<u8>,
    sha256: String,
    modified: Option<u64>,
    value: Value,
    accepted_summary: Value,
    completeness: u32,
}

fn source_file(
    kind: &Kind,
    captures: &Captures,
    bytes: Vec<u8>,
    modified: Option<u64>,
) -> Result<SourceFile, Reject> {
    let value = parse(&bytes)?;
    let accepted = kind.validate(captures, &value)?;
    Ok(SourceFile {
        sha256: sha256_hex(&bytes),
        bytes,
        modified,
        value,
        accepted_summary: accepted.summary,
        completeness: accepted.completeness,
    })
}

/// The file now at a target.
struct Existing {
    bytes: Vec<u8>,
    sha256: String,
    modified: Option<u64>,
    /// `None` when it is not JSON.
    value: Option<Value>,
    /// `None` when it holds no valid calibration.
    summary: Option<Value>,
}

/// `Ok(None)` when there is no file; `Err` when there is one that cannot be read.
fn read_existing(
    kind: &Kind,
    captures: &Captures,
    path: &Path,
) -> Result<Option<Existing>, String> {
    match fs::symlink_metadata(path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.to_string()),
        Ok(metadata) if !metadata.is_file() => return Err("not a regular file".to_owned()),
        Ok(_) => {}
    }
    let (bytes, modified) =
        read_limited(path).map_err(|reject| reject.detail.unwrap_or_default())?;
    let value = parse(&bytes).ok();
    let summary = value
        .as_ref()
        .and_then(|value| kind.validate(captures, value).ok())
        .map(|accepted| accepted.summary);
    Ok(Some(Existing {
        sha256: sha256_hex(&bytes),
        bytes,
        modified,
        value,
        summary,
    }))
}

fn read_limited(path: &Path) -> Result<(Vec<u8>, Option<u64>), Reject> {
    let metadata =
        fs::metadata(path).map_err(|e| Reject::new(Reason::Unreadable, e.to_string()))?;
    if metadata.len() > MAX_FILE_BYTES {
        return Err(Reject::new(Reason::TooLarge, format!("{} bytes", metadata.len())));
    }
    let bytes = fs::read(path).map_err(|e| Reject::new(Reason::Unreadable, e.to_string()))?;
    if bytes.len() as u64 > MAX_FILE_BYTES {
        return Err(Reject::new(Reason::TooLarge, format!("{} bytes", bytes.len())));
    }
    let modified = metadata
        .modified()
        .ok()
        .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
        .map(|age| u64::try_from(age.as_millis()).unwrap_or(u64::MAX));
    Ok((bytes, modified))
}

fn strip_bom(bytes: &[u8]) -> &[u8] {
    bytes.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(bytes)
}

fn parse(bytes: &[u8]) -> Result<Value, Reject> {
    serde_json::from_slice(strip_bom(bytes))
        .map_err(|e| Reject::new(Reason::InvalidJson, e.to_string()))
}

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

/// What importing `source` writes, and what that does to the current file.
struct Plan {
    status: Status,
    bytes: Vec<u8>,
}

fn plan(kind: &Kind, source: &SourceFile, existing: Option<&Existing>) -> Plan {
    match kind.rule.apply {
        Apply::Replace => {
            let status = match existing {
                None => Status::New,
                Some(existing) if existing.value.as_ref() == Some(&source.value) => {
                    Status::Identical
                }
                Some(_) => Status::Overwrite,
            };
            // The agent reads these files as plain UTF-8, so a BOM would hide them.
            Plan {
                status,
                bytes: strip_bom(&source.bytes).to_vec(),
            }
        }
        Apply::Fields(keys) => {
            let current = existing
                .and_then(|existing| existing.value.as_ref())
                .and_then(Value::as_object);
            let mut merged = current.cloned().unwrap_or_default();
            for &key in keys {
                match source.value.get(key) {
                    Some(value) => {
                        merged.insert(key.to_owned(), value.clone());
                    }
                    None => {
                        merged.remove(key);
                    }
                }
            }
            let status = match (existing, current) {
                (None, _) => Status::New,
                (Some(_), Some(current)) if *current == merged => Status::Identical,
                (Some(_), Some(_)) => Status::Merge,
                (Some(_), None) => Status::Overwrite,
            };
            let mut bytes = serde_json::to_vec_pretty(&Value::Object(merged)).unwrap_or_default();
            bytes.push(b'\n');
            Plan { status, bytes }
        }
    }
}

/// A confirmed file, checked again and ready to write.
struct Step {
    kind: &'static Kind,
    captures: Captures,
    target: String,
    path: PathBuf,
    previous: Option<Vec<u8>>,
    status: Status,
    bytes: Vec<u8>,
}

type WriteFile<'a> = &'a dyn Fn(&Path, &[u8]) -> io::Result<()>;

pub(crate) fn import_at(
    data_dir: &Path,
    request: &ImportRequest,
    now: chrono::DateTime<chrono::Local>,
    write: WriteFile,
) -> Result<ImportReport, String> {
    if request.items.is_empty() {
        return Err(failure(INVALID, "nothing selected"));
    }
    let root = source_root(&request.root)?;
    let base = base_components(&root);
    let mut targets = BTreeSet::new();
    let mut steps = Vec::with_capacity(request.items.len());
    for item in &request.items {
        if !targets.insert(item.target.as_str()) {
            return Err(failure(INVALID, &item.target));
        }
        steps.push(prepare(data_dir, &root, &base, item)?);
    }
    let changes: Vec<&Step> = steps
        .iter()
        .filter(|step| step.status != Status::Identical)
        .collect();
    let backup = back_up(data_dir, &changes, now, write)?;
    let mut written: Vec<&Step> = Vec::new();
    for &step in &changes {
        if let Err(error) = write(&step.path, &step.bytes) {
            let error = failure(WRITE_FAILED, format!("{}: {error}", step.target));
            return Err(restore(&written, error, backup.as_ref(), write));
        }
        written.push(step);
    }
    for step in &written {
        if let Err(detail) = verify(step) {
            let error = failure(VERIFY_FAILED, format!("{}: {detail}", step.target));
            return Err(restore(&written, error, backup.as_ref(), write));
        }
    }
    let backup_rel = backup.map(|(_, rel)| rel);
    let imported = steps
        .iter()
        .map(|step| ImportedFile {
            kind: step.kind.rule.kind,
            target: step.target.clone(),
            status: step.status,
            backup: backup_rel
                .as_ref()
                .filter(|_| step.previous.is_some() && step.status != Status::Identical)
                .map(|dir| format!("{dir}/{}", step.target)),
        })
        .collect();
    Ok(ImportReport {
        imported,
        backup_dir: backup_rel,
    })
}

/// Check a confirmed file again: same content, same target, current file unchanged.
fn prepare(
    data_dir: &Path,
    root: &Path,
    base: &[String],
    item: &ImportItem,
) -> Result<Step, String> {
    let rel = relative_components(&item.source).ok_or_else(|| failure(INVALID, &item.source))?;
    let path = rel.iter().fold(root.to_path_buf(), |path, part| path.join(part));
    match fs::symlink_metadata(&path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            return Err(failure(SOURCE_MISSING, &item.source));
        }
        Err(e) => return Err(failure(INVALID, format!("{}: {e}", item.source))),
        Ok(metadata) if !metadata.is_file() => return Err(failure(INVALID, &item.source)),
        Ok(_) => {}
    }
    let components: Vec<&str> = base
        .iter()
        .map(String::as_str)
        .chain(rel.iter().copied())
        .collect();
    let Placement::Known {
        kind,
        captures,
        target,
    } = registry::place(&components)
    else {
        return Err(failure(INVALID, &item.source));
    };
    if target != item.target {
        return Err(failure(INVALID, &item.source));
    }
    let (bytes, modified) = read_limited(&path)
        .map_err(|reject| failure(INVALID, reject_detail(&item.source, reject)))?;
    if sha256_hex(&bytes) != item.sha256 {
        return Err(failure(STALE, &item.source));
    }
    let source = source_file(kind, &captures, bytes, modified)
        .map_err(|reject| failure(INVALID, reject_detail(&item.source, reject)))?;
    if let Some(missing) = kind.missing_companion(data_dir, &target) {
        return Err(failure(INVALID, format!("{}: {missing} missing", item.source)));
    }
    let target_path = data_path(data_dir, &target);
    if same_file(&path, &target_path) {
        return Err(failure(INVALID, &item.source));
    }
    let existing = read_existing(kind, &captures, &target_path)
        .map_err(|e| failure(TARGET_UNREADABLE, format!("{target}: {e}")))?;
    if existing.as_ref().map(|existing| existing.sha256.as_str()) != item.existing_sha256.as_deref()
    {
        return Err(failure(STALE, &target));
    }
    let plan = plan(kind, &source, existing.as_ref());
    Ok(Step {
        kind,
        captures,
        target,
        path: target_path,
        previous: existing.map(|existing| existing.bytes),
        status: plan.status,
        bytes: plan.bytes,
    })
}

fn reject_detail(source: &str, reject: Reject) -> String {
    match reject.detail {
        Some(detail) => format!("{source}: {detail}"),
        None => source.to_owned(),
    }
}

/// Copy every file about to be replaced into a new timestamped folder.
fn back_up(
    data_dir: &Path,
    changes: &[&Step],
    now: chrono::DateTime<chrono::Local>,
    write: WriteFile,
) -> Result<Option<(PathBuf, String)>, String> {
    if changes.iter().all(|step| step.previous.is_none()) {
        return Ok(None);
    }
    let parent = data_path(data_dir, BACKUP_DIR);
    fs::create_dir_all(&parent).map_err(|e| failure(BACKUP_FAILED, e))?;
    let stamp = now.format("%Y%m%d-%H%M%S").to_string();
    let mut created = None;
    for attempt in 0..100 {
        let name = if attempt == 0 {
            stamp.clone()
        } else {
            format!("{stamp}-{attempt}")
        };
        let dir = parent.join(&name);
        match fs::create_dir(&dir) {
            Ok(()) => {
                created = Some((dir, format!("{BACKUP_DIR}/{name}")));
                break;
            }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(failure(BACKUP_FAILED, e)),
        }
    }
    let (dir, rel) = created.ok_or_else(|| failure(BACKUP_FAILED, "no free folder name"))?;
    for step in changes {
        if let Some(previous) = &step.previous {
            if let Err(e) = write(&data_path(&dir, &step.target), previous) {
                let _ = fs::remove_dir_all(&dir);
                return Err(failure(BACKUP_FAILED, format!("{}: {e}", step.target)));
            }
        }
    }
    Ok(Some((dir, rel)))
}

/// Put back what `written` replaced and remove what it added.
fn restore(
    written: &[&Step],
    error: String,
    backup: Option<&(PathBuf, String)>,
    write: WriteFile,
) -> String {
    let mut failed = Vec::new();
    for step in written.iter().rev() {
        let result = match &step.previous {
            Some(previous) => write(&step.path, previous),
            None => fs::remove_file(&step.path),
        };
        if let Err(e) = result {
            failed.push(format!("{}: {e}", step.target));
        }
    }
    if failed.is_empty() {
        return error;
    }
    let kept = backup.map_or_else(String::new, |(_, rel)| format!("; backup in {rel}"));
    failure(ROLLBACK_FAILED, format!("{error}; {}{kept}", failed.join("; ")))
}

/// Read a written file back: it must hold what was written and be valid calibration.
fn verify(step: &Step) -> Result<(), String> {
    let bytes = fs::read(&step.path).map_err(|e| e.to_string())?;
    if bytes != step.bytes {
        return Err("content differs after writing".to_owned());
    }
    let value = parse(&bytes).map_err(|reject| reject.detail.unwrap_or_default())?;
    step.kind
        .validate(&step.captures, &value)
        .map(drop)
        .map_err(|reject| reject.detail.unwrap_or_else(|| "invalid".to_owned()))
}

/// An absolute folder the user picked, normalized.
fn source_root(root: &str) -> Result<PathBuf, String> {
    let root = root.trim();
    if root.is_empty() {
        return Err(failure(SOURCE_MISSING, "empty path"));
    }
    let path = maapetit_storage::normalize_path(root);
    if !path.is_absolute() {
        return Err(failure(SOURCE_MISSING, "not an absolute path"));
    }
    if !path.is_dir() {
        return Err(failure(SOURCE_MISSING, path.display()));
    }
    Ok(path)
}

/// Folder names of `root`, so a file's anchor can reach above the picked folder.
fn base_components(root: &Path) -> Vec<String> {
    root.components()
        .filter_map(|component| match component {
            Component::Normal(part) => Some(part.to_string_lossy().into_owned()),
            _ => None,
        })
        .collect()
}

/// The parts of a path the scan reported: plain names only, so it stays in the folder.
fn relative_components(source: &str) -> Option<Vec<&str>> {
    let parts: Vec<&str> = source.split('/').collect();
    let plain = |part: &&str| {
        !part.contains(['\\', ':'])
            && matches!(
                Path::new(part).components().collect::<Vec<_>>().as_slice(),
                [Component::Normal(_)]
            )
    };
    parts.iter().all(plain).then_some(parts)
}

fn data_path(base: &Path, rel: &str) -> PathBuf {
    rel.split('/').fold(base.to_path_buf(), |path, part| path.join(part))
}

fn same_file(a: &Path, b: &Path) -> bool {
    matches!((fs::canonicalize(a), fs::canonicalize(b)), (Ok(a), Ok(b)) if a == b)
}
