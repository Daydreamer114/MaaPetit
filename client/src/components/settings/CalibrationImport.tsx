import { useCallback, useEffect, useMemo, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { FolderOpen, FolderSearch, Loader2, ScanSearch } from 'lucide-react';
import clsx from 'clsx';
import { toast } from 'sonner';

import { ConfirmDialog } from '@/components/ConfirmDialog';
import { DesktopOnlyWrapper } from '@/components/ui/DesktopOnlyWrapper';
import { HelpTip } from '@/components/ui/HelpTip';
import {
  chosenCandidate,
  chosenImports,
  defaultChoices,
  getCalibrationLayout,
  importCalibration,
  importItem,
  parseImportError,
  scanCalibration,
  type CalibrationLayout,
  type CalibrationSummary,
  type Choice,
  type ImportReport,
  type ImportStatus,
  type ScanReport,
  type TargetGroup,
} from '@/services/calibrationImport';
import { useAppStore } from '@/stores/appStore';
import { getDataPath, isTauri, joinPath, openDirectory } from '@/utils/paths';

const STATUS_PILL: Record<ImportStatus, string> = {
  new: 'mp-pill-ok',
  overwrite: 'mp-pill-warn',
  merge: 'mp-pill-accent',
  identical: 'mp-pill-neutral',
};

/** `{island_id}` reads as `<island_id>`, the way paths are written in the docs. */
export function displayPattern(pattern: string): string {
  return pattern.replace(/\{([a-z_]+)\}/g, '<$1>');
}

async function openDataDir(rel: string) {
  await openDirectory(joinPath(await getDataPath(), rel));
}

/** Import calibration from an old install or a backup; see issue #771. */
export function CalibrationImport() {
  const { t, i18n } = useTranslation();
  const running = useAppStore((state) => state.instances.some((instance) => instance.isRunning));
  const [layout, setLayout] = useState<CalibrationLayout | null>(null);
  const [layoutFailed, setLayoutFailed] = useState(false);
  const [root, setRoot] = useState('');
  const [report, setReport] = useState<ScanReport | null>(null);
  const [choices, setChoices] = useState<Record<string, Choice>>({});
  const [busy, setBusy] = useState<'scan' | 'import' | null>(null);
  const [error, setError] = useState('');
  const [result, setResult] = useState<ImportReport | null>(null);
  const [confirming, setConfirming] = useState(false);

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

  const errorMessage = useCallback(
    (cause: unknown) => {
      const { key, detail } = parseImportError(cause);
      if (!key) return detail;
      const message = t(`calibrationImport.errors.${key}`, { defaultValue: t('calibrationImport.errors.unknown') });
      return detail ? t('calibrationImport.withDetail', { message, detail }) : message;
    },
    [t],
  );

  const dateFormat = useMemo(
    () => new Intl.DateTimeFormat(i18n.language, { dateStyle: 'medium', timeStyle: 'short' }),
    [i18n.language],
  );
  const formatTime = (ms: number | null) => (ms == null ? '—' : dateFormat.format(new Date(ms)));
  const formatNumber = (value: number) => value.toLocaleString(i18n.language, { maximumFractionDigits: 4 });

  const formatSummary = (summary: CalibrationSummary | null) => {
    if (!summary) return t('calibrationImport.noValues');
    const parts = Object.entries(summary).flatMap(([key, value]) => {
      if (typeof value !== 'number') return [];
      if (key === 'points') return [t('calibrationImport.values.points', { count: value })];
      const text = t(`calibrationImport.values.${key}`, { value: formatNumber(value), defaultValue: '' });
      if (key === 'degPerMousePx' && summary.dppMeasured !== undefined) {
        return [`${text} ${t(summary.dppMeasured ? 'calibrationImport.measured' : 'calibrationImport.defaultValue')}`];
      }
      return text ? [text] : [];
    });
    return parts.join(' · ');
  };

  const describeParams = (params: Record<string, string>) => {
    const parts: string[] = [];
    if (params.mode) parts.push(t(params.mode === 'pond' ? 'optionEditor.flickPond' : 'optionEditor.flickCoastal'));
    if (params.width && params.height) parts.push(`${params.width}×${params.height}`);
    if (params.island_id) parts.push(t('calibrationImport.island', { id: params.island_id }));
    return parts.join(' · ');
  };

  const scan = async (folder = root) => {
    const target = folder.trim();
    if (!target || busy) return;
    setBusy('scan');
    setError('');
    setResult(null);
    try {
      const next = await scanCalibration(target);
      setReport(next);
      setChoices(defaultChoices(next));
    } catch (cause) {
      setReport(null);
      setError(errorMessage(cause));
    } finally {
      setBusy(null);
    }
  };

  const pick = async () => {
    if (!isTauri() || busy) return;
    const { open } = await import('@tauri-apps/plugin-dialog');
    const selected = await open({
      directory: true,
      multiple: false,
      title: t('calibrationImport.pickTitle'),
      defaultPath: root.trim() || undefined,
    });
    if (typeof selected === 'string' && selected.trim()) {
      setRoot(selected);
      await scan(selected);
    }
  };

  const chosen = chosenImports(report, choices);
  const replacing = chosen.filter(({ candidate }) => candidate.status !== 'new').length;

  const runImport = async () => {
    if (!report || chosen.length === 0 || running || busy) return;
    setConfirming(false);
    setBusy('import');
    setError('');
    try {
      const done = await importCalibration(
        report.root,
        chosen.map(({ group, candidate }) => importItem(group, candidate)),
      );
      setResult(done);
      toast.success(t('calibrationImport.done', { count: done.imported.length }));
      await refreshLayout();
      // The preview is out of date now: show what the folder holds against the new files.
      const next = await scanCalibration(report.root);
      setReport(next);
      setChoices(defaultChoices(next));
    } catch (cause) {
      setError(errorMessage(cause));
    } finally {
      setBusy(null);
    }
  };

  const setChoice = (group: TargetGroup, update: Partial<Choice>) =>
    setChoices((current) => ({
      ...current,
      [group.target]: { ...(current[group.target] ?? { candidate: 0, selected: false }), ...update },
    }));

  return (
    <div className="mp-card">
      <div className="mp-card-head">
        <div className="inline-flex min-w-0 items-center gap-1">
          <h3 className="mp-card-title">{t('calibrationImport.title')}</h3>
          <HelpTip alwaysVisible content={t('calibrationImport.hint')} />
        </div>
      </div>

      <div className="border-b border-border px-4 py-3">
        <div className="mb-2 text-xs font-medium text-text-secondary">{t('calibrationImport.locations')}</div>
        {layout ? (
          <ul className="space-y-1.5">
            {layout.kinds.map((kind) => (
              <li key={kind.kind} className="flex items-center gap-2 text-xs">
                <span className="w-36 shrink-0 text-text-primary">{t(`calibrationImport.kinds.${kind.kind}`)}</span>
                <code className="min-w-0 flex-1 truncate font-mono text-text-secondary" title={displayPattern(kind.pattern)}>
                  {displayPattern(kind.pattern)}
                </code>
                <span className="mp-pill mp-pill-neutral shrink-0">
                  {t('calibrationImport.present', { count: kind.present })}
                </span>
                {isTauri() && (
                  <button
                    type="button"
                    className="mp-icon-btn shrink-0"
                    title={t('calibrationImport.openDir')}
                    aria-label={t('calibrationImport.openDir')}
                    onClick={() => void openDataDir(kind.openDir)}
                  >
                    <FolderOpen className="h-4 w-4" />
                  </button>
                )}
              </li>
            ))}
          </ul>
        ) : layoutFailed ? (
          <p className="text-xs text-text-muted">{t('calibrationImport.layoutUnavailable')}</p>
        ) : (
          <Loader2 className="h-4 w-4 animate-spin text-text-muted" aria-hidden />
        )}
      </div>

      <DesktopOnlyWrapper embedded>
        <div className="space-y-3 px-4 py-3">
          <div className="flex flex-wrap items-center gap-2">
            <input
              className="mp-input min-w-0 flex-1 text-sm"
              value={root}
              placeholder={t('calibrationImport.sourcePlaceholder')}
              aria-label={t('calibrationImport.source')}
              disabled={busy !== null}
              onChange={(event) => setRoot(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === 'Enter') void scan();
              }}
            />
            <button type="button" className="mp-btn mp-btn-sm" disabled={busy !== null} onClick={() => void pick()}>
              <FolderSearch className="h-4 w-4" />
              {t('calibrationImport.pick')}
            </button>
            <button
              type="button"
              className="mp-btn mp-btn-sm mp-btn-primary"
              disabled={busy !== null || !root.trim()}
              onClick={() => void scan()}
            >
              {busy === 'scan' ? <Loader2 className="h-4 w-4 animate-spin" /> : <ScanSearch className="h-4 w-4" />}
              {t('calibrationImport.scan')}
            </button>
          </div>

          {error && (
            <p role="alert" className="text-xs text-error">
              {error}
            </p>
          )}

          {result && (
            <div className="space-y-1 rounded-lg border border-success/30 bg-success/10 px-3 py-2 text-xs text-text-primary">
              <div>{t('calibrationImport.done', { count: result.imported.length })}</div>
              {result.backupDir && (
                <div className="flex flex-wrap items-center gap-2">
                  <span className="break-all">{t('calibrationImport.backedUp', { dir: result.backupDir })}</span>
                  <button
                    type="button"
                    className="mp-btn mp-btn-sm mp-btn-ghost"
                    onClick={() => void openDataDir(result.backupDir ?? '')}
                  >
                    <FolderOpen className="h-4 w-4" />
                    {t('calibrationImport.openBackup')}
                  </button>
                </div>
              )}
              <div className="text-text-secondary">{t('calibrationImport.effective')}</div>
            </div>
          )}

          {report && (
            <div className="space-y-3">
              <div className="text-xs text-text-secondary">
                {t('calibrationImport.found', { count: report.groups.length, rejected: report.rejected.length })}
              </div>
              {report.insideDataDir && <p className="text-xs text-warning">{t('calibrationImport.insideDataDir')}</p>}
              {report.truncated && <p className="text-xs text-warning">{t('calibrationImport.truncated')}</p>}

              {report.groups.length > 0 && (
                <ul className="divide-y divide-border rounded-lg border border-border">
                  {report.groups.map((group) => {
                    const choice = choices[group.target] ?? { candidate: 0, selected: false };
                    const candidate = chosenCandidate(group, choice);
                    const identical = candidate.status === 'identical';
                    const params = describeParams(group.params);
                    return (
                      <li key={group.target} className="flex items-start gap-3 px-3 py-2.5">
                        <input
                          type="checkbox"
                          className="mt-1 h-4 w-4 shrink-0 accent-accent"
                          checked={choice.selected && !identical}
                          disabled={identical || busy !== null}
                          aria-label={t('calibrationImport.selectTarget', { target: group.target })}
                          onChange={(event) => setChoice(group, { selected: event.target.checked })}
                        />
                        <div className="min-w-0 flex-1 space-y-1">
                          <div className="flex flex-wrap items-center gap-2">
                            <span className="text-sm font-medium text-text-primary">
                              {t(`calibrationImport.kinds.${group.kind}`)}
                            </span>
                            {params && <span className="text-xs text-text-secondary">{params}</span>}
                            <span className={clsx('mp-pill', STATUS_PILL[candidate.status])}>
                              {t(`calibrationImport.status.${candidate.status}`)}
                            </span>
                          </div>
                          <div className="break-all font-mono text-xs text-text-secondary">
                            {candidate.source} → {group.target}
                          </div>
                          <div className="text-xs text-text-muted">
                            {t('calibrationImport.sourceInfo', {
                              time: formatTime(candidate.modified),
                              values: formatSummary(candidate.summary),
                            })}
                          </div>
                          {group.existing && (
                            <div className="text-xs text-text-muted">
                              {t('calibrationImport.currentInfo', {
                                time: formatTime(group.existing.modified),
                                values: formatSummary(group.existing.summary),
                              })}
                            </div>
                          )}
                          {candidate.olderThanExisting && !identical && (
                            <div className="text-xs text-warning">{t('calibrationImport.olderThanCurrent')}</div>
                          )}
                          {candidate.copies.length > 0 && (
                            <div className="text-xs text-text-muted" title={candidate.copies.join('\n')}>
                              {t('calibrationImport.copies', { count: candidate.copies.length })}
                            </div>
                          )}
                          {group.candidates.length > 1 && (
                            <select
                              className="mp-input h-8 w-full max-w-full text-xs"
                              aria-label={t('calibrationImport.chooseCandidate', { target: group.target })}
                              value={choice.candidate}
                              disabled={busy !== null}
                              onChange={(event) => {
                                const index = Number(event.target.value);
                                const next = group.candidates[index];
                                setChoice(group, { candidate: index, selected: next?.status !== 'identical' });
                              }}
                            >
                              {group.candidates.map((option, index) => (
                                <option key={option.sha256} value={index}>
                                  {t('calibrationImport.candidateOption', {
                                    source: option.source,
                                    time: formatTime(option.modified),
                                  })}
                                </option>
                              ))}
                            </select>
                          )}
                        </div>
                      </li>
                    );
                  })}
                </ul>
              )}

              {report.rejected.length > 0 && (
                <div className="space-y-1.5">
                  <div className="text-xs font-medium text-text-secondary">
                    {t('calibrationImport.rejectedTitle', { count: report.rejected.length })}
                  </div>
                  <ul className="max-h-48 space-y-1 overflow-auto rounded-lg border border-border px-3 py-2 text-xs">
                    {report.rejected.map((file) => (
                      <li key={file.source} className="break-all">
                        <span className="font-mono text-text-secondary">{file.source}</span>
                        <span className="text-text-primary"> — {t(`calibrationImport.reasons.${file.reason}`)}</span>
                        {file.detail && <span className="text-text-muted"> ({file.detail})</span>}
                      </li>
                    ))}
                  </ul>
                </div>
              )}

              {report.groups.length > 0 && (
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className={clsx('text-xs', running ? 'text-warning' : 'text-text-muted')}>
                    {running
                      ? t('calibrationImport.stopTasks')
                      : t('calibrationImport.backupNote', { dir: layout?.backupDir ?? 'config/calibration_backups' })}
                  </span>
                  <button
                    type="button"
                    className="mp-btn mp-btn-sm mp-btn-primary"
                    disabled={chosen.length === 0 || running || busy !== null}
                    onClick={() => setConfirming(true)}
                  >
                    {busy === 'import' && <Loader2 className="h-4 w-4 animate-spin" />}
                    {t('calibrationImport.import', { count: chosen.length })}
                  </button>
                </div>
              )}
            </div>
          )}
        </div>
      </DesktopOnlyWrapper>

      <ConfirmDialog
        open={confirming}
        title={t('calibrationImport.confirmTitle')}
        message={t('calibrationImport.confirm', { count: chosen.length, replaced: replacing })}
        confirmText={t('calibrationImport.import', { count: chosen.length })}
        cancelText={t('common.cancel')}
        confirmOnEnter={false}
        confirmDisabled={chosen.length === 0 || running || busy !== null}
        onConfirm={() => void runImport()}
        onCancel={() => setConfirming(false)}
      />
    </div>
  );
}
