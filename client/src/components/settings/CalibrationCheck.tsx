import { useCallback, useEffect, useMemo, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { FolderOpen, ListChecks, Loader2 } from 'lucide-react';
import clsx from 'clsx';

import { HelpTip } from '@/components/ui/HelpTip';
import {
  checkCalibration,
  countByStatus,
  getCalibrationLayout,
  type CalibrationLayout,
  type CalibrationSummary,
  type CheckedFile,
  type CheckReport,
  type CheckStatus,
} from '@/services/calibrationCheck';
import { getDataPath, isTauri, joinPath, openDirectory } from '@/utils/paths';

const STATUS_PILL: Record<CheckStatus, string> = {
  valid: 'mp-pill-ok',
  default: 'mp-pill-neutral',
  invalid: 'mp-pill-danger',
};

/** `{island_id}` reads as `<island_id>`, the way paths are written in the docs. */
export function displayPattern(pattern: string): string {
  return pattern.replace(/\{([a-z_]+)\}/g, '<$1>');
}

async function openDataDir(rel: string) {
  await openDirectory(joinPath(await getDataPath(), rel));
}

/**
 * Where this version keeps each kind of calibration, and a check of the files there.
 * Users copy calibration from an old install themselves; the check only reads (issue #771).
 */
export function CalibrationCheck() {
  const { t } = useTranslation();
  const [layout, setLayout] = useState<CalibrationLayout | null>(null);
  const [layoutFailed, setLayoutFailed] = useState(false);
  const [report, setReport] = useState<CheckReport | null>(null);
  const [checking, setChecking] = useState(false);
  const [error, setError] = useState('');

  const refreshLayout = useCallback(async () => {
    try {
      setLayout(await getCalibrationLayout());
      setLayoutFailed(false);
    } catch {
      setLayoutFailed(true);
    }
  }, []);

  useEffect(() => {
    void refreshLayout();
  }, [refreshLayout]);

  const runCheck = async () => {
    if (checking) return;
    setChecking(true);
    setError('');
    try {
      setReport(await checkCalibration());
    } catch (cause) {
      setReport(null);
      setError(cause instanceof Error ? cause.message : String(cause));
    } finally {
      setChecking(false);
    }
    // Files may have been added since the page opened.
    await refreshLayout();
  };

  return (
    <div className="mp-card">
      <div className="mp-card-head">
        <div className="inline-flex min-w-0 items-center gap-1">
          <h3 className="mp-card-title">{t('calibrationCheck.title')}</h3>
          <HelpTip alwaysVisible content={t('calibrationCheck.hint')} />
        </div>
      </div>

      <CalibrationLocations layout={layout} failed={layoutFailed} />

      <div className="space-y-3 px-4 py-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="text-xs text-text-muted">{t('calibrationCheck.effective')}</span>
          <button
            type="button"
            className="mp-btn mp-btn-sm mp-btn-primary"
            disabled={checking}
            onClick={() => void runCheck()}
          >
            {checking ? <Loader2 className="h-4 w-4 animate-spin" /> : <ListChecks className="h-4 w-4" />}
            {t('calibrationCheck.check')}
          </button>
        </div>

        {error && (
          <p role="alert" className="text-xs text-error">
            {t('calibrationCheck.failed', { message: error })}
          </p>
        )}

        {report && <CheckResult report={report} layout={layout} />}
      </div>
    </div>
  );
}

/** The place of each kind under the data directory, with a button to open its folder. */
export function CalibrationLocations({ layout, failed }: { layout: CalibrationLayout | null; failed: boolean }) {
  const { t } = useTranslation();
  return (
    <div className="border-b border-border px-4 py-3">
      <div className="mb-2 text-xs font-medium text-text-secondary">{t('calibrationCheck.locations')}</div>
      {layout ? (
        <ul className="space-y-1.5">
          {layout.kinds.map((kind) => (
            <li key={kind.kind} className="flex items-center gap-2 text-xs">
              <span className="w-36 shrink-0 text-text-primary">{t(`calibrationCheck.kinds.${kind.kind}`)}</span>
              <code className="min-w-0 flex-1 truncate font-mono text-text-secondary" title={displayPattern(kind.pattern)}>
                {displayPattern(kind.pattern)}
              </code>
              <span className="mp-pill mp-pill-neutral shrink-0">
                {t('calibrationCheck.present', { count: kind.present })}
              </span>
              {isTauri() && (
                <button
                  type="button"
                  className="mp-icon-btn shrink-0"
                  title={t('calibrationCheck.openDir')}
                  aria-label={t('calibrationCheck.openDir')}
                  onClick={() => void openDataDir(kind.openDir)}
                >
                  <FolderOpen className="h-4 w-4" />
                </button>
              )}
            </li>
          ))}
        </ul>
      ) : failed ? (
        <p className="text-xs text-text-muted">{t('calibrationCheck.layoutUnavailable')}</p>
      ) : (
        <Loader2 className="h-4 w-4 animate-spin text-text-muted" aria-hidden />
      )}
    </div>
  );
}

/** Each file the check found, whether the agent uses it and, if not, why. */
export function CheckResult({ report, layout }: { report: CheckReport; layout: CalibrationLayout | null }) {
  const { t, i18n } = useTranslation();
  const dateFormat = useMemo(
    () => new Intl.DateTimeFormat(i18n.language, { dateStyle: 'medium', timeStyle: 'short' }),
    [i18n.language],
  );
  const formatNumber = (value: number) => value.toLocaleString(i18n.language, { maximumFractionDigits: 4 });

  const formatSummary = (summary: CalibrationSummary) =>
    Object.entries(summary)
      .flatMap(([key, value]) => {
        if (typeof value !== 'number') return [];
        if (key === 'points') return [t('calibrationCheck.values.points', { count: value })];
        const text = t(`calibrationCheck.values.${key}`, { value: formatNumber(value), defaultValue: '' });
        if (key === 'degPerMousePx' && summary.dppMeasured !== undefined) {
          return [`${text} ${t(summary.dppMeasured ? 'calibrationCheck.measured' : 'calibrationCheck.defaultValue')}`];
        }
        return text ? [text] : [];
      })
      .join(' · ');

  const describeParams = (params: Record<string, string>) => {
    const parts: string[] = [];
    if (params.mode) parts.push(t(params.mode === 'pond' ? 'optionEditor.flickPond' : 'optionEditor.flickCoastal'));
    if (params.width && params.height) parts.push(`${params.width}×${params.height}`);
    if (params.island_id) parts.push(t('calibrationCheck.island', { id: params.island_id }));
    return parts.join(' · ');
  };

  const describeReason = (file: CheckedFile) => {
    if (!file.reason) return '';
    const message = t(`calibrationCheck.reasons.${file.reason}`);
    return file.detail ? t('calibrationCheck.withDetail', { message, detail: file.detail }) : message;
  };

  /** Where a file of a known kind belongs when the check cannot name the exact path. */
  const kindPattern = (file: CheckedFile) => {
    if (file.expected || file.reason !== 'unknownLocation' || !file.kind) return null;
    const pattern = layout?.kinds.find((kind) => kind.kind === file.kind)?.pattern;
    return pattern ? displayPattern(pattern) : null;
  };

  const counts = countByStatus(report);

  return (
    <div className="space-y-3">
      <div className="text-xs text-text-secondary">
        {report.files.length === 0
          ? t('calibrationCheck.empty')
          : t('calibrationCheck.summary', { valid: counts.valid, defaults: counts.default, invalid: counts.invalid })}
      </div>
      {report.truncated && <p className="text-xs text-warning">{t('calibrationCheck.truncated')}</p>}

      {report.files.length > 0 && (
        <ul className="divide-y divide-border rounded-lg border border-border">
          {report.files.map((file) => {
            const params = describeParams(file.params);
            const reason = describeReason(file);
            const pattern = kindPattern(file);
            return (
              <li key={file.path} className="space-y-1 px-3 py-2.5">
                <div className="flex flex-wrap items-center gap-2">
                  <span className={clsx('mp-pill', STATUS_PILL[file.status])}>
                    {t(`calibrationCheck.status.${file.status}`)}
                  </span>
                  <span className="text-sm font-medium text-text-primary">
                    {file.kind ? t(`calibrationCheck.kinds.${file.kind}`) : t('calibrationCheck.unknownKind')}
                  </span>
                  {params && <span className="text-xs text-text-secondary">{params}</span>}
                </div>
                <div className="break-all font-mono text-xs text-text-secondary">{file.path}</div>
                {file.summary && <div className="text-xs text-text-muted">{formatSummary(file.summary)}</div>}
                {reason && (
                  <div className={clsx('text-xs', file.status === 'invalid' ? 'text-warning' : 'text-text-muted')}>
                    {reason}
                  </div>
                )}
                {file.expected && (
                  <div className="break-all text-xs text-text-secondary">
                    {t('calibrationCheck.expected', { path: file.expected })}
                  </div>
                )}
                {pattern && (
                  <div className="break-all text-xs text-text-secondary">
                    {t('calibrationCheck.expectedPattern', { pattern })}
                  </div>
                )}
                {file.modified != null && (
                  <div className="text-xs text-text-muted">
                    {t('calibrationCheck.modified', { time: dateFormat.format(new Date(file.modified)) })}
                  </div>
                )}
              </li>
            );
          })}
        </ul>
      )}
    </div>
  );
}
