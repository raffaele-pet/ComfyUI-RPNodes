export const distance = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

/**
 * Real meters for one unit of the reconstruction. With more than one reference, least squares:
 * long lines weigh more.
 */
export function metersPerUnit(measures) {
    let numerator = 0, denominator = 0;
    for (const {a, b, meters} of measures ?? []) {
        const units = distance(a, b);
        if (!meters || meters <= 0 || units < 1e-6) continue;
        numerator += meters * units;
        denominator += units * units;
    }
    return denominator > 0 ? numerator / denominator : 1;
}

const UNITS = {mm: .001, cm: .01, m: 1};

/** Accepts "1.2 m", "80cm", "800 mm". Without a unit, 10 and above are centimeters. */
export function parseLength(input) {
    const match = input.trim().toLowerCase().replace(",", ".").match(/^(\d*\.?\d+)\s*(mm|cm|m)?$/);
    if (!match) return null;
    const value = Number(match[1]);
    const meters = value * (match[2] ? UNITS[match[2]] : value >= 10 ? .01 : 1);
    return Number.isFinite(meters) && meters >= .001 && meters <= 1000 ? meters : null;
}

export function formatLength(meters, locale) {
    if (meters < .995) return `${(meters * 100).toLocaleString(locale, {maximumFractionDigits: meters < .1 ? 1 : 0})} cm`;
    return `${meters.toLocaleString(locale, {minimumFractionDigits: 2, maximumFractionDigits: 2})} m`;
}

/**
 * 3D files seldom declare their unit. Picks the one that gives furniture a plausible size;
 * if none does, the longest side becomes one meter.
 */
export function guessUnitScale(size) {
    const longest = Math.max(...size);
    if (!(longest > 0)) return 1;
    for (const factor of [1, .01, .001, .0254]) {
        const meters = longest * factor;
        if (meters >= .2 && meters <= 6) return factor;
    }
    return 1 / longest;
}
