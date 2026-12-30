/* Product tiles as in the shop of balticml/recommendation-engine (web/shop.js): flat
   stripes for the colours a name mentions, otherwise what the product is. Pure functions. */

/** @type {Record<string, string>} colour words of product names and their flat colours */
export const COLOURS = {
  red: "#B23A3A",
  pink: "#E8A3B6",
  blue: "#3D6FA8",
  green: "#4E8A5A",
  ivory: "#EFE7D2",
  white: "#FFFFFF",
  black: "#111111",
  gold: "#C9A23A",
  silver: "#BFC6C9",
  purple: "#7A5AA5",
  yellow: "#E9C84E",
  orange: "#DD7B3A",
  brown: "#7B5434",
  grey: "#8E9BA1",
};
/** @type {Record<string, string>} */
const COLOUR_ALIASES = { cream: "ivory", gray: "grey" };

/** @param {string} word lower case */
function colourOf(word) {
  const colour = COLOUR_ALIASES[word] ?? word;
  return Object.hasOwn(COLOURS, colour) ? colour : undefined;
}

/**
 * The colours a product name mentions, in order, at most three: "Red White Bunting" → [red, white].
 * @param {string} name
 * @returns {string[]}
 */
export function swatchColours(name) {
  /** @type {string[]} */
  const out = [];
  for (const word of name.toLowerCase().match(/[a-z]+/g) ?? []) {
    const colour = colourOf(word);
    if (colour && !out.includes(colour)) out.push(colour);
  }
  return out.slice(0, 3);
}

/** Words at the end of a name that describe a product rather than name its type. */
const NOT_A_TYPE = new Set(
  (
    "design designs set sets large small medium mini jumbo assorted colour colours retrospot polkadot " +
    "spotty spot spots paisley christmas garden girl boy home metal font tier tiers vintage doily skull " +
    "suki spaceboy woodland fairy pantry rustic charm style scandinavian english french antique classic " +
    "regency the and with for"
  ).split(" "),
);

/**
 * What a product is, from its name: "Regency Cakestand 3 Tier" → "Cakestand".
 * @param {string} name
 * @returns {string} "" when the name has no word of three letters or more
 */
export function typeWord(name) {
  const words = (name.match(/[A-Za-z][A-Za-z']*/g) ?? []).filter((w) => w.length >= 3);
  /** @param {string} w */
  const isType = (w) => !NOT_A_TYPE.has(w.toLowerCase()) && !colourOf(w.toLowerCase());
  const word = words.findLast(isType) ?? words.at(-1) ?? "";
  return word && word[0].toUpperCase() + word.slice(1).toLowerCase();
}

/** @param {number} gbp */
export function formatPrice(gbp) {
  return `£${gbp.toLocaleString("en-GB", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
}
