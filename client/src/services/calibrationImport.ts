/** Calibration import: the host finds calibration in an old folder and copies what the user confirms. */
import { invoke } from '@tauri-apps/api/core';
import { query } from './hostClient';

export type ImportStatus = 'new' | 'overwrite' | 'merge' | 'identical';

export type RejectReason =
  | 'unreadable'
  | 'tooLarge'
  | 'invalidJson'
  | 'invalidFormat'
  | 'unsupportedVersion'
  | 'mismatch'
  | 'outOfRange'
  | 'noCalibration'
  | 'unknownLocation'
  | 'unknownName'
  | 'ambiguous'
  | 'targetUnreadable'
  | 'companionMissing';

export interface KindLayout {
  kind: string;
  /** Path under the data directory; `{slot}` stands for a mode, size or island id. */
  pattern: string;
  dir: string;
  /** The deepest part of `dir` that exists; empty for the data directory. */
  openDir: string;
  present: number;
}

export interface CalibrationLayout {
  kinds: KindLayout[];
  backupDir: string;
}

export type CalibrationSummary = Record<string, number | boolean>;

export interface ExistingFile {
  sha256: string;
  modified: number | null;
  /** `null` when the current file holds no valid calibration. */
  summary: CalibrationSummary | null;
}

export interface Candidate {
  /** Path under the scanned folder. */
  source: string;
  /** Other paths with the same content. */
  copies: string[];
  sha256: string;
  modified: number | null;
  summary: CalibrationSummary;
  status: ImportStatus;
  olderThanExisting: boolean;
}

export interface TargetGroup {
  kind: string;
  target: string;
  params: Record<string, string>;
  existing: ExistingFile | null;
  /** Newest first; the first is the default choice. */
  candidates: Candidate[];
  selected: boolean;
}

export interface RejectedFile {
  source: string;
  kind: string | null;
  target: string | null;
  reason: RejectReason;
  detail: string | null;
}

export interface ScanReport {
  root: string;
  insideDataDir: boolean;
  truncated: boolean;
  groups: TargetGroup[];
  rejected: RejectedFile[];
}

export interface ImportItem {
  source: string;
  sha256: string;
  target: string;
  existingSha256: string | null;
}

export interface ImportedFile {
  kind: string;
  target: string;
  status: ImportStatus;
  backup: string | null;
}

export interface ImportReport {
  imported: ImportedFile[];
  backupDir: string | null;
}

export const getCalibrationLayout = () =>
  query<CalibrationLayout>('calibration_import_layout', '/calibration/layout');

/** Desktop only: the folder is read on this machine. */
export const scanCalibration = (root: string) => invoke<ScanReport>('calibration_import_scan', { root });

/** Desktop only. Fails without writing anything if a file changed since the scan. */
export const importCalibration = (root: string, items: ImportItem[]) =>
  invoke<ImportReport>('calibration_import_apply', { request: { root, items, confirmed: true } });

/** The candidate a group imports, by index, and whether it is ticked. */
export type Choice = { candidate: number; selected: boolean };

/** The host's defaults: the newest candidate, ticked unless it changes nothing or is older. */
export function defaultChoices(report: ScanReport): Record<string, Choice> {
  return Object.fromEntries(
    report.groups.map((group) => [group.target, { candidate: 0, selected: group.selected }]),
  );
}

/** The candidate shown for a group. */
export function chosenCandidate(group: TargetGroup, choice: Choice | undefined): Candidate {
  return group.candidates[choice?.candidate ?? 0] ?? group.candidates[0];
}

/** Ticked groups with their candidates; a candidate identical to the current file is never sent. */
export function chosenImports(report: ScanReport | null, choices: Record<string, Choice>) {
  return (report?.groups ?? []).flatMap((group) => {
    const choice = choices[group.target];
    const candidate = chosenCandidate(group, choice);
    return choice?.selected && candidate && candidate.status !== 'identical' ? [{ group, candidate }] : [];
  });
}

/** The import item for a group's chosen candidate. */
export function importItem(group: TargetGroup, candidate: Candidate): ImportItem {
  return {
    source: candidate.source,
    sha256: candidate.sha256,
    target: group.target,
    existingSha256: group.existing?.sha256 ?? null,
  };
}

/** Split a host error `CALIBRATION_IMPORT_<CODE>: detail` into a message key and its detail. */
export function parseImportError(error: unknown): { key: string | null; detail: string } {
  const text = error instanceof Error ? error.message : String(error);
  const match = /CALIBRATION_IMPORT_([A-Z_]+)(?::\s*([\s\S]*))?/.exec(text);
  if (!match) return { key: null, detail: text };
  const key = match[1].toLowerCase().replace(/_([a-z])/g, (_, letter: string) => letter.toUpperCase());
  return { key, detail: match[2]?.trim() ?? '' };
}
