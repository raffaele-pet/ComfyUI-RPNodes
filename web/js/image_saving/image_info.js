/** Size and proportions of an image, as the RP nodes write them below a preview: `1600 × 1200 | 4:3`. */
export function imageInfo(width, height) {
    let a = width, b = height;
    while (b) [a, b] = [b, a % b];
    return `${width} × ${height} | ${width / a}:${height / a}`;
}
