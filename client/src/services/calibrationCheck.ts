/** Calibration check: where each kind of calibration file belongs, and whether the agent can use what is there. */
import { query } from './hostClient';

export type CheckStatus = 'valid' | 'default' | 'invalid';

export type CheckReason =
  | 'unreadable'
  | 'tooLarge'
  | 'byteOrderMark'
  | 'invalidJson'
  | 'invalidFormat'
  | 'unsupportedVersion'
  | 'mismatch'
  | 'outOfRange'
  | 'noCalibration'
  | 'misplaced'
  | 'unknownLocation'
  | 'unknownName'
  | 'ambiguous'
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
}

export type CalibrationSummary = Record<string, number | boolean>;

export interface CheckedFile {
  /** Path under the data directory. */
  path: string;
  kind: string | null;
  params: Record<string, string>;
  status: CheckStatus;
  reason: CheckReason | null;
  /** The value or path that shows the reason. */
  detail: string | null;
  /** Where a misplaced file belongs. */
  expected: string | null;
  /** The values of a file whose content is valid. */
  summary: CalibrationSummary | null;
  /** Milliseconds since the Unix epoch. */
  modified: number | null;
}

export interface CheckReport {
  files: CheckedFile[];
  truncated: boolean;
}

export const getCalibrationLayout = () =>
  query<CalibrationLayout>('get_calibration_layout', '/calibration/layout');

/** Reads only the calibration folders of the data directory; changes nothing. */
export const checkCalibration = () => query<CheckReport>('check_calibration', '/calibration/check');

export function countByStatus(report: CheckReport): Record<CheckStatus, number> {
  const counts: Record<CheckStatus, number> = { valid: 0, default: 0, invalid: 0 };
  for (const file of report.files) counts[file.status] += 1;
  return counts;
}
