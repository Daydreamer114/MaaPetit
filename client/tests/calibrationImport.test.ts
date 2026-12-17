import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it, vi } from 'vitest';

import { CalibrationImport, displayPattern } from '@/components/settings/CalibrationImport';
import {
  chosenImports,
  defaultChoices,
  importItem,
  parseImportError,
  type Candidate,
  type ImportStatus,
  type ScanReport,
} from '@/services/calibrationImport';

vi.mock('react-i18next', () => ({
  useTranslation: () => ({ t: (key: string) => key, i18n: { language: 'en-US' } }),
}));
vi.mock('@tauri-apps/api/core', () => ({ invoke: vi.fn() }));
vi.mock('@/services/hostClient', () => ({ query: vi.fn(() => new Promise(() => {})) }));
const env = vi.hoisted(() => ({ tauri: true, running: false }));
vi.mock('@/utils/paths', () => ({
  isTauri: () => env.tauri,
  getDataPath: vi.fn(),
  joinPath: vi.fn(),
  openDirectory: vi.fn(),
}));
vi.mock('@/stores/appStore', () => ({
  useAppStore: (select: (state: unknown) => unknown) =>
    select({ instances: [{ id: 'main', isRunning: env.running }] }),
}));

function candidate(source: string, status: ImportStatus): Candidate {
  return { source, copies: [], sha256: `sha-${source}`, modified: 1, summary: {}, status, olderThanExisting: false };
}

const report: ScanReport = {
  root: 'D:/MaaPetit-old',
  insideDataDir: false,
  truncated: false,
  rejected: [],
  groups: [
    {
      kind: 'castAimGlobal',
      target: 'config/cast_aim_v2/pond-1280x720.json',
      params: { mode: 'pond', width: '1280', height: '720' },
      existing: { sha256: 'current', modified: 2, summary: { x: 3 } },
      candidates: [candidate('config/cast_aim_v2/pond-1280x720.json', 'overwrite'), candidate('bak/cast_aim_v2/pond-1280x720.json', 'identical')],
      selected: true,
    },
    {
      kind: 'flickLegacy',
      target: 'config/flick_calibration/pond-1280x720.json',
      params: { mode: 'pond', width: '1280', height: '720' },
      existing: null,
      candidates: [candidate('config/flick_calibration/pond-1280x720.json', 'new')],
      selected: false,
    },
    {
      kind: 'islandMotion',
      target: 'cache/islands/home_00ff00ff/calibration.json',
      params: { island_id: 'home_00ff00ff' },
      existing: { sha256: 'island', modified: 3, summary: null },
      candidates: [candidate('cache/islands/home_00ff00ff/calibration.json', 'identical')],
      selected: false,
    },
  ],
};

describe('calibration import selection', () => {
  it('starts from the host defaults', () => {
    const choices = defaultChoices(report);
    expect(chosenImports(report, choices).map(({ group }) => group.kind)).toEqual(['castAimGlobal']);
  });

  it('never sends a candidate identical to the current file', () => {
    const choices = defaultChoices(report);
    choices['config/cast_aim_v2/pond-1280x720.json'] = { candidate: 1, selected: true };
    choices['config/flick_calibration/pond-1280x720.json'] = { candidate: 0, selected: true };
    choices['cache/islands/home_00ff00ff/calibration.json'] = { candidate: 0, selected: true };
    expect(chosenImports(report, choices).map(({ group }) => group.kind)).toEqual(['flickLegacy']);
  });

  it('sends the hashes the preview showed', () => {
    const [chosen] = chosenImports(report, defaultChoices(report));
    expect(importItem(chosen.group, chosen.candidate)).toEqual({
      source: 'config/cast_aim_v2/pond-1280x720.json',
      sha256: 'sha-config/cast_aim_v2/pond-1280x720.json',
      target: 'config/cast_aim_v2/pond-1280x720.json',
      existingSha256: 'current',
    });
    expect(importItem(report.groups[1], report.groups[1].candidates[0]).existingSha256).toBeNull();
  });
});

describe('calibration import errors', () => {
  it.each([
    ['CALIBRATION_IMPORT_STALE: config/flick_calibration/pond-1280x720.json', 'stale', 'config/flick_calibration/pond-1280x720.json'],
    [new Error('API POST /x failed (409): CALIBRATION_IMPORT_SOURCE_MISSING'), 'sourceMissing', ''],
    ['CALIBRATION_IMPORT_ROLLBACK_FAILED: a: denied; backup in config/calibration_backups/1', 'rollbackFailed', 'a: denied; backup in config/calibration_backups/1'],
    ['disk full', null, 'disk full'],
  ])('reads %s', (error, key, detail) => {
    expect(parseImportError(error)).toEqual({ key, detail });
  });
});

describe('calibration import card', () => {
  const render = () => renderToStaticMarkup(createElement(CalibrationImport));

  it('shows paths the way the docs write them', () => {
    expect(displayPattern('cache/islands/{island_id}/calibration.json')).toBe('cache/islands/<island_id>/calibration.json');
    expect(displayPattern('config/cast_aim_v2/{mode}-{width}x{height}.json')).toBe(
      'config/cast_aim_v2/<mode>-<width>x<height>.json',
    );
  });

  it('offers folder picking and scanning on the desktop', () => {
    const html = render();
    expect(html).toContain('calibrationImport.title');
    expect(html).toContain('calibrationImport.pick');
    // Nothing to scan until a folder is given.
    expect(html).toMatch(/<button[^>]*disabled=""[^>]*>(?:(?!<\/button>).)*calibrationImport\.scan<\/button>/);
    expect(html).not.toContain('common.desktopOnly');
  });

  it('keeps the import desktop-only in the browser', () => {
    env.tauri = false;
    try {
      expect(render()).toContain('common.desktopOnly');
    } finally {
      env.tauri = true;
    }
  });
});
