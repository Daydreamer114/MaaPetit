import { useEffect, useMemo } from 'react';
import { createPortal } from 'react-dom';
import { useTranslation } from 'react-i18next';
import clsx from 'clsx';
import {
  BookOpen,
  Bug,
  ChevronsUp,
  Compass,
  CookingPot,
  Fish,
  Footprints,
  Gift,
  Hand,
  MessageSquareMore,
  Music,
  RotateCcw,
  Shell,
  Sparkles,
  Utensils,
  X,
  type LucideIcon,
} from 'lucide-react';
import { useAppStore } from '@/stores/appStore';
import {
  getExplorationStatusLabel,
  setExplorationEnabled,
  useExplorationStore,
} from '@/services/explorationService';
import {
  explorationFeatures,
  type ExplorationCategory,
  type ExplorationFeature,
  type ExplorationOption,
} from '@/types/exploration';
import { SwitchTrack } from './ui/SwitchTrack';

export interface AssistItemMeta {
  key: ExplorationFeature;
  category: ExplorationCategory;
  icon: LucideIcon;
}

export const ASSIST_ITEMS: readonly AssistItemMeta[] = [
  { key: 'AssistDialogue', category: 'explore', icon: MessageSquareMore },
  { key: 'AssistPickup', category: 'explore', icon: Hand },
  { key: 'AssistAutoJump', category: 'explore', icon: ChevronsUp },
  { key: 'AssistAutoEat', category: 'explore', icon: Utensils },
  { key: 'AssistFishing', category: 'activity', icon: Fish },
  { key: 'AssistAutoCatch', category: 'activity', icon: Shell },
  { key: 'AssistAutoBug', category: 'activity', icon: Bug },
  { key: 'AssistRhythm', category: 'activity', icon: Music },
  { key: 'AssistCooking', category: 'activity', icon: CookingPot },
  { key: 'AssistFootprints', category: 'claim', icon: Footprints },
  { key: 'AssistEncyclopedia', category: 'claim', icon: BookOpen },
];

interface CategoryMeta {
  id: ExplorationCategory;
  icon: LucideIcon;
  badgeTone: string;
  countTone: string;
}

const CATEGORIES: readonly CategoryMeta[] = [
  {
    id: 'explore',
    icon: Compass,
    badgeTone: 'bg-sky-500/16 text-sky-700 dark:text-sky-300',
    countTone: 'bg-sky-500/16 text-sky-700 dark:text-sky-300',
  },
  {
    id: 'activity',
    icon: Fish,
    badgeTone: 'bg-emerald-500/16 text-emerald-700 dark:text-emerald-300',
    countTone: 'bg-emerald-500/16 text-emerald-700 dark:text-emerald-300',
  },
  {
    id: 'claim',
    icon: Gift,
    badgeTone: 'bg-amber-500/16 text-amber-700 dark:text-amber-300',
    countTone: 'bg-amber-500/16 text-amber-700 dark:text-amber-300',
  },
];

export interface ResidentAssistModalProps {
  open: boolean;
  onClose: () => void;
  hotkeyLabel: string;
}

export function ResidentAssistModal({
  open,
  onClose,
  hotkeyLabel,
}: ResidentAssistModalProps) {
  const { t } = useTranslation();
  const explorationSettings = useAppStore((state) => state.explorationSettings);
  const { enabled: assistEnabled, status: assistStatus, error: assistError } =
    useExplorationStore();

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        event.stopPropagation();
        onClose();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [open, onClose]);

  const selectedCount = useMemo(
    () => ASSIST_ITEMS.filter((item) => !!explorationSettings[item.key]).length,
    [explorationSettings],
  );
  const totalCount = ASSIST_ITEMS.length;

  if (!open) return null;

  const handleToggleFeature = (feature: ExplorationOption, next: boolean) => {
    const store = useAppStore.getState();
    store.setExplorationFeature(feature, next);
    if (!next && useExplorationStore.getState().enabled) {
      const stillAny = explorationFeatures.some(
        ({ key }) => key !== feature && !!store.explorationSettings[key],
      );
      if (!stillAny) {
        setExplorationEnabled(false);
      }
    }
  };

  const handleToggleMaster = (next: boolean) => {
    if (!next) {
      setExplorationEnabled(false);
      return;
    }
    const store = useAppStore.getState();
    const hasAny = explorationFeatures.some(({ key }) => !!store.explorationSettings[key]);
    if (!hasAny) return;
    setExplorationEnabled(true);
  };

  const handleToggleCategory = (category: ExplorationCategory, enableAll: boolean) => {
    const store = useAppStore.getState();
    const items = ASSIST_ITEMS.filter((item) => item.category === category);
    for (const item of items) {
      store.setExplorationFeature(item.key, enableAll);
    }
    if (!enableAll && useExplorationStore.getState().enabled) {
      const updated = useAppStore.getState().explorationSettings;
      const stillAny = explorationFeatures.some(({ key }) => !!updated[key]);
      if (!stillAny) {
        setExplorationEnabled(false);
      }
    }
  };

  const handleDisableAll = () => {
    const store = useAppStore.getState();
    for (const item of ASSIST_ITEMS) {
      store.setExplorationFeature(item.key, false);
    }
    if (useExplorationStore.getState().enabled) {
      setExplorationEnabled(false);
    }
  };

  const handleResetDefaults = () => {
    const store = useAppStore.getState();
    for (const feature of explorationFeatures) {
      store.setExplorationFeature(feature.key, feature.defaultValue);
    }
  };

  return createPortal(
    <div
      className="fixed inset-0 z-[130] flex items-center justify-center bg-black/55 p-4 backdrop-blur-[2px]"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-label={t('residentAssist.modalTitle')}
        className="flex max-h-[86vh] w-full max-w-3xl flex-col overflow-hidden rounded-2xl border border-border bg-bg-secondary shadow-2xl"
      >
        {/* 顶栏：标题、总开关与状态（与侧栏常驻卡片风格统一） */}
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-border bg-bg-primary/60 px-5 py-3.5">
          <div className="flex min-w-0 items-center gap-3">
            <div
              className={clsx(
                'flex h-9 w-9 shrink-0 items-center justify-center rounded-xl transition-colors',
                assistEnabled
                  ? assistStatus === 'error'
                    ? 'bg-warning/15 text-warning'
                    : 'bg-accent/15 text-accent'
                  : 'bg-bg-tertiary text-text-secondary',
              )}
            >
              <Sparkles className="h-5 w-5" />
            </div>
            <div className="min-w-0">
              <div className="flex flex-wrap items-center gap-1.5">
                <h2 className="text-[15px] font-semibold tracking-tight text-text-primary">
                  {t('residentAssist.modalTitle')}
                </h2>
                <span className="rounded border border-border/70 bg-bg-tertiary px-1.5 py-0.5 font-mono text-xs font-medium leading-none text-text-primary/90">
                  {hotkeyLabel}
                </span>
                <span
                  className={clsx(
                    'inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-xs font-semibold leading-none',
                    assistEnabled
                      ? assistStatus === 'running'
                        ? 'bg-accent/18 text-accent'
                        : assistStatus === 'error'
                          ? 'bg-warning/18 text-warning'
                          : 'bg-bg-tertiary text-text-secondary'
                      : 'bg-bg-tertiary text-text-secondary',
                  )}
                >
                  <span
                    className={clsx(
                      'h-1.5 w-1.5 rounded-full',
                      assistEnabled
                        ? assistStatus === 'running'
                          ? 'bg-accent animate-pulse'
                          : assistStatus === 'error'
                            ? 'bg-warning'
                            : 'bg-text-secondary'
                        : 'bg-text-secondary/70',
                    )}
                  />
                  {getExplorationStatusLabel(assistStatus)}
                </span>
              </div>
              <p className="mt-1 text-xs text-text-secondary">
                {t('residentAssist.modalSubtitle', {
                  selected: selectedCount,
                  total: totalCount,
                })}
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2.5">
            <label
              className={clsx(
                'relative flex cursor-pointer items-center gap-2.5 rounded-xl border px-3 py-1.5 text-xs font-semibold transition-colors',
                assistEnabled
                  ? assistStatus === 'error'
                    ? 'border-warning/45 bg-warning/12 text-warning'
                    : 'border-accent/40 bg-accent/12 text-accent'
                  : 'border-border/80 bg-bg-secondary text-text-primary hover:border-accent/35 hover:bg-bg-hover',
                selectedCount === 0 && !assistEnabled && 'opacity-50 cursor-not-allowed',
              )}
              title={t('residentAssist.masterTooltip')}
            >
              <span>{t('residentAssist.masterSwitchLabel')}</span>
              <input
                type="checkbox"
                role="switch"
                className="peer sr-only"
                disabled={selectedCount === 0 && !assistEnabled}
                checked={assistEnabled}
                onChange={(event) => handleToggleMaster(event.target.checked)}
              />
              <SwitchTrack checked={assistEnabled} />
            </label>
            <button
              type="button"
              onClick={onClose}
              className="rounded-xl p-1.5 text-text-secondary transition-colors hover:bg-bg-hover hover:text-text-primary"
              aria-label={t('residentAssist.closeConfig')}
            >
              <X className="h-5 w-5" />
            </button>
          </div>
        </div>

        {/* 错误提示栏 */}
        {assistError && (
          <div className="border-b border-warning/30 bg-warning/10 px-5 py-2 text-xs text-warning">
            {assistError}
          </div>
        )}

        {/* 主体：按场景分组的语义色块卡片 */}
        <div className="flex-1 space-y-3.5 overflow-y-auto p-4 sm:p-5">
          {CATEGORIES.map((category) => {
            const GroupIcon = category.icon;
            const items = ASSIST_ITEMS.filter((item) => item.category === category.id);
            const groupSelected = items.filter((item) => !!explorationSettings[item.key]).length;
            const allOn = groupSelected === items.length;
            return (
              <section
                key={category.id}
                className="rounded-xl border border-border/70 bg-bg-primary/45 p-3.5 space-y-2.5"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex min-w-0 items-center gap-2">
                    <span
                      className={clsx(
                        'flex h-6 w-6 shrink-0 items-center justify-center rounded-lg',
                        category.badgeTone,
                      )}
                    >
                      <GroupIcon className="h-3.5 w-3.5" />
                    </span>
                    <h3 className="text-[13px] font-semibold text-text-primary">
                      {t(`residentAssist.groups.${category.id}.title`)}
                    </h3>
                    <span
                      className={clsx(
                        'rounded-md px-1.5 py-0.5 text-xs font-semibold tabular-nums leading-none',
                        groupSelected > 0 ? category.countTone : 'bg-bg-tertiary text-text-secondary',
                      )}
                    >
                      {groupSelected}/{items.length}
                    </span>
                    <span className="hidden truncate text-xs text-text-secondary sm:inline">
                      · {t(`residentAssist.groups.${category.id}.desc`)}
                    </span>
                  </div>
                  <button
                    type="button"
                    onClick={() => handleToggleCategory(category.id, !allOn)}
                    className="rounded-lg border border-border/80 bg-bg-secondary/90 px-2.5 py-1 text-xs font-medium text-text-primary/90 transition-colors hover:border-accent/45 hover:text-accent"
                  >
                    {allOn
                      ? t('residentAssist.disableGroup')
                      : t('residentAssist.enableGroup')}
                  </button>
                </div>

                <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                  {items.map((item) => {
                    const Icon = item.icon;
                    const checked = !!explorationSettings[item.key];
                    const isLive = assistEnabled && checked;
                    const itemLabel = t(`residentAssist.features.${item.key}.label`);
                    const itemHint = t(`residentAssist.features.${item.key}.hint`);
                    return (
                      <div key={item.key} className="flex flex-col gap-1.5">
                      <label
                        className={clsx(
                          'relative flex cursor-pointer items-start justify-between gap-3 rounded-xl border p-3 transition-colors',
                          checked
                            ? isLive && assistStatus === 'error'
                              ? 'border-warning/45 bg-warning/10'
                              : 'border-accent/40 bg-accent/8'
                            : 'border-border/70 bg-bg-secondary/80 hover:border-border-strong hover:bg-bg-hover/65',
                        )}
                      >
                        <div className="flex min-w-0 items-start gap-2.5">
                          <div
                            className={clsx(
                              'mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-lg transition-colors',
                              checked
                                ? isLive && assistStatus === 'error'
                                  ? 'bg-warning/18 text-warning'
                                  : category.badgeTone
                                : 'bg-bg-tertiary text-text-secondary',
                            )}
                          >
                            <Icon className="h-4 w-4" />
                          </div>
                          <div className="min-w-0">
                            <div className="flex items-center gap-1.5">
                              <span className="text-[13px] font-semibold leading-tight text-text-primary">
                                {itemLabel}
                              </span>
                              {isLive && assistStatus === 'running' && (
                                <span className="h-1.5 w-1.5 shrink-0 rounded-full bg-accent" />
                              )}
                            </div>
                            <p className="mt-1 text-xs leading-relaxed text-text-secondary">
                              {itemHint}
                            </p>
                          </div>
                        </div>
                        <div className="pt-0.5 shrink-0">
                          <input
                            type="checkbox"
                            role="switch"
                            className="peer sr-only"
                            checked={checked}
                            onChange={(event) =>
                              handleToggleFeature(item.key, event.target.checked)
                            }
                          />
                          <SwitchTrack checked={checked} />
                        </div>
                      </label>
                      {item.key === 'AssistRhythm' && (
                        <label
                          className={clsx(
                            'ml-3 flex items-start justify-between gap-3 rounded-xl border border-border/60 bg-bg-secondary/60 px-3 py-2 transition-colors',
                            checked
                              ? 'cursor-pointer hover:border-border-strong'
                              : 'cursor-not-allowed opacity-60',
                          )}
                        >
                          <div className="min-w-0">
                            <div className="text-[12px] font-semibold text-text-primary">
                              {t('residentAssist.features.AssistRhythmAudio.label')}
                            </div>
                            <p className="mt-0.5 text-[11px] leading-relaxed text-text-secondary">
                              {t('residentAssist.features.AssistRhythmAudio.hint')}
                            </p>
                          </div>
                          <div className="shrink-0 pt-0.5">
                            <input
                              type="checkbox"
                              role="switch"
                              className="peer sr-only"
                              disabled={!checked}
                              checked={!!explorationSettings.AssistRhythmAudio}
                              onChange={(event) =>
                                handleToggleFeature('AssistRhythmAudio', event.target.checked)
                              }
                            />
                            <SwitchTrack checked={!!explorationSettings.AssistRhythmAudio} />
                          </div>
                        </label>
                      )}
                      </div>
                    );
                  })}
                </div>
              </section>
            );
          })}
        </div>

        {/* 底栏：快捷操作与性能说明 */}
        <div className="flex flex-wrap items-center justify-between gap-2 border-t border-border bg-bg-primary/60 px-5 py-3">
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={handleResetDefaults}
              className="inline-flex items-center gap-1.5 rounded-xl border border-border/80 bg-bg-secondary px-3 py-1.5 text-xs font-medium text-text-primary/90 transition-colors hover:border-accent/45 hover:text-accent"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              {t('residentAssist.resetDefaults')}
            </button>
            <button
              type="button"
              onClick={handleDisableAll}
              disabled={selectedCount === 0}
              className="rounded-xl border border-border/80 bg-bg-secondary px-3 py-1.5 text-xs font-medium text-text-primary/90 transition-colors hover:border-warning/45 hover:text-warning disabled:opacity-45"
            >
              {t('residentAssist.disableAll')}
            </button>
          </div>
          <div className="flex items-center gap-3">
            <span className="hidden text-xs text-text-secondary md:inline">
              {t('residentAssist.expandedSaveHint')}
            </span>
            <button
              type="button"
              onClick={onClose}
              className="rounded-xl bg-accent px-4 py-1.5 text-xs font-semibold text-on-accent transition-colors hover:bg-accent-hover"
            >
              {t('residentAssist.done')}
            </button>
          </div>
        </div>
      </div>
    </div>,
    document.body,
  );
}
