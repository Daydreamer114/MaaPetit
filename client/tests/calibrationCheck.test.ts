import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it, vi } from 'vitest';

import {
  CalibrationCheck,
  CalibrationLocations,
  CheckResult,
  displayPattern,
} from '@/components/settings/CalibrationCheck';
import { countByStatus, type CalibrationLayout, type CheckedFile, type CheckReport } from '@/services/calibrationCheck';

// Show the options next to each key, so a row can be read back from the markup.
function translate(key: string, options?: Record<string, unknown>) {
  const shown = Object.entries(options ?? {}).filter(([name]) => name !== 'defaultValue');
  return shown.length ? `${key}(${shown.map(([name, value]) => `${name}=${String(value)}`).join(', ')})` : key;
}

vi.mock('react-i18next', () => ({
  useTranslation: () => ({ t: translate, i18n: { language: 'en-US' } }),
}));
vi.mock('@tauri-apps/api/core', () => ({ invoke: vi.fn() }));
vi.mock('@/services/hostClient', () => ({ query: vi.fn(() => new Promise(() => {})) }));
const env = vi.hoisted(() => ({ tauri: true }));
vi.mock('@/utils/paths', () => ({
  isTauri: () => env.tauri,
  getDataPath: vi.fn(),
  joinPath: vi.fn(),
  openDirectory: vi.fn(),
}));

function file(path: string, fields: Partial<CheckedFile>): CheckedFile {
  return {
    path,
    kind: null,
    params: {},
    status: 'invalid',
    reason: null,
    detail: null,
    expected: null,
    summary: null,
    modified: null,
    ...fields,
  };
}

const layout: CalibrationLayout = {
  kinds: [
    {
      kind: 'castAimGlobal',
      pattern: 'config/cast_aim_v2/{mode}-{width}x{height}.json',
      dir: 'config/cast_aim_v2',
      openDir: 'config/cast_aim_v2',
      present: 2,
    },
    {
      kind: 'islandMotion',
      pattern: 'cache/islands/{island_id}/calibration.json',
      dir: 'cache/islands',
      openDir: 'cache',
      present: 0,
    },
  ],
};

const pond = { mode: 'pond', width: '1280', height: '720' };

const report: CheckReport = {
  truncated: false,
  files: [
    file('config/cast_aim_v2/pond-1280x720.json', {
      kind: 'castAimGlobal',
      params: pond,
      status: 'valid',
      summary: { x: 3.25, y: 4 },
      modified: Date.UTC(2026, 11, 1),
    }),
    file('config/cast_aim_v2/coastal-1280x720.json', {
      kind: 'castAimGlobal',
      params: { mode: 'coastal', width: '1280', height: '720' },
      reason: 'byteOrderMark',
      detail: 'UTF-8 BOM',
    }),
    file('config/cast_aim_v2/old/pond-2560x1440.json', {
      kind: 'castAimGlobal',
      reason: 'misplaced',
      expected: 'config/cast_aim_v2/pond-2560x1440.json',
    }),
    file('cache/islands/calibration.json', { kind: 'islandMotion', reason: 'unknownLocation' }),
    file('cache/islands/def_00000000/calibration.json', {
      kind: 'islandMotion',
      params: { island_id: 'def_00000000' },
      status: 'default',
      reason: 'noCalibration',
      detail: 'default values only',
    }),
    file('cache/player_profile.json', {
      kind: 'crossIslandPrior',
      status: 'valid',
      summary: { degPerMousePx: 0.12, dppMeasured: true },
    }),
    file('config/cast_aim_v2/notes.json', { reason: 'unknownName' }),
  ],
};

/** The markup of the row for `path`. */
function row(html: string, path: string): string {
  const rows = html.split('<li ').filter((item) => item.includes(`>${path}<`));
  expect(rows).toHaveLength(1);
  return rows[0];
}

describe('calibration check', () => {
  it('shows paths the way the docs write them', () => {
    expect(displayPattern('cache/islands/{island_id}/calibration.json')).toBe('cache/islands/<island_id>/calibration.json');
    expect(displayPattern('config/cast_aim_v2/{mode}-{width}x{height}.json')).toBe(
      'config/cast_aim_v2/<mode>-<width>x<height>.json',
    );
  });

  it('counts files by verdict', () => {
    expect(countByStatus(report)).toEqual({ valid: 2, default: 1, invalid: 4 });
    expect(countByStatus({ files: [], truncated: false })).toEqual({ valid: 0, default: 0, invalid: 0 });
  });

  it('checks on the desktop and in the browser alike', () => {
    for (const tauri of [true, false]) {
      env.tauri = tauri;
      try {
        const html = renderToStaticMarkup(createElement(CalibrationCheck));
        expect(html).toContain('calibrationCheck.title');
        expect(html).toMatch(/<button(?![^>]*disabled)[^>]*>(?:(?!<\/button>).)*calibrationCheck\.check<\/button>/);
        expect(html).not.toContain('common.desktopOnly');
      } finally {
        env.tauri = true;
      }
    }
  });

  it('offers to open the calibration folders only on the desktop', () => {
    const render = () => renderToStaticMarkup(createElement(CalibrationLocations, { layout, failed: false }));
    const desktop = render();
    expect(desktop).toContain('config/cast_aim_v2/&lt;mode&gt;-&lt;width&gt;x&lt;height&gt;.json');
    expect(desktop).toContain('calibrationCheck.present(count=2)');
    expect(desktop.match(/aria-label="calibrationCheck\.openDir"/g)).toHaveLength(2);

    env.tauri = false;
    try {
      const browser = render();
      expect(browser).toContain('cache/islands/&lt;island_id&gt;/calibration.json');
      expect(browser).not.toContain('calibrationCheck.openDir');
    } finally {
      env.tauri = true;
    }
  });

  it('says why a file is not used and where it belongs', () => {
    const html = renderToStaticMarkup(createElement(CheckResult, { report, layout }));
    expect(html).toContain('calibrationCheck.summary(valid=2, defaults=1, invalid=4)');

    const valid = row(html, 'config/cast_aim_v2/pond-1280x720.json');
    expect(valid).toContain('mp-pill-ok');
    expect(valid).toContain('calibrationCheck.kinds.castAimGlobal');
    expect(valid).toContain('optionEditor.flickPond · 1280×720');
    expect(valid).toContain('calibrationCheck.values.x(value=3.25) · calibrationCheck.values.y(value=4)');
    expect(valid).toContain('calibrationCheck.modified(time=');
    expect(valid).not.toContain('calibrationCheck.reasons');

    const bom = row(html, 'config/cast_aim_v2/coastal-1280x720.json');
    expect(bom).toContain('mp-pill-danger');
    expect(bom).toContain('calibrationCheck.withDetail(message=calibrationCheck.reasons.byteOrderMark, detail=UTF-8 BOM)');

    const misplaced = row(html, 'config/cast_aim_v2/old/pond-2560x1440.json');
    expect(misplaced).toContain('calibrationCheck.reasons.misplaced');
    expect(misplaced).toContain('calibrationCheck.expected(path=config/cast_aim_v2/pond-2560x1440.json)');

    const loose = row(html, 'cache/islands/calibration.json');
    expect(loose).toContain('calibrationCheck.reasons.unknownLocation');
    expect(loose).toContain('calibrationCheck.expectedPattern(pattern=cache/islands/&lt;island_id&gt;/calibration.json)');

    const defaults = row(html, 'cache/islands/def_00000000/calibration.json');
    expect(defaults).toContain('mp-pill-neutral');
    expect(defaults).toContain('calibrationCheck.island(id=def_00000000)');

    const profile = row(html, 'cache/player_profile.json');
    expect(profile).toContain('calibrationCheck.values.degPerMousePx(value=0.12) calibrationCheck.measured');

    const unknown = row(html, 'config/cast_aim_v2/notes.json');
    expect(unknown).toContain('calibrationCheck.unknownKind');
    expect(unknown).toContain('calibrationCheck.reasons.unknownName');
    expect(unknown).not.toContain('calibrationCheck.expectedPattern');
  });

  it('says when nothing was found or the check stopped early', () => {
    const render = (checked: CheckReport) =>
      renderToStaticMarkup(createElement(CheckResult, { report: checked, layout: null }));
    expect(render({ files: [], truncated: false })).toContain('calibrationCheck.empty');
    const truncated = render({ files: report.files.slice(0, 1), truncated: true });
    expect(truncated).toContain('calibrationCheck.truncated');
    expect(truncated).toContain('calibrationCheck.summary(valid=1, defaults=0, invalid=0)');
  });
});
