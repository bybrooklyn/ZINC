// Constants for the markdown code-block renderer: language/fence handling and CSS classes.

/** Parsing and escaping helpers for the markdown code-block renderer. */
export const CODE_BLOCK = {
  AMPERSAND_REGEX: /&/g,
  /** Language fallback used when no language is specified. */
  DEFAULT_LANGUAGE: "text",
  /** Matches opening/closing markdown code fences. */
  FENCE_PATTERN: /^```|\n```/g,
  GT_REGEX: />/g,
  /** Short form of the class prefix that names a code element's language (`lang-ts`). */
  LANG_CLASS_PREFIX: "lang-",
  /** Class prefix that names a code element's language (`language-ts`). */
  LANGUAGE_CLASS_PREFIX: "language-",
  /** Matches the language specifier at the start of a code fence. */
  LANG_PATTERN: /^(\w*)\n?/,
  LT_REGEX: /</g,
  /** Classes that opt a code element out of highlighting. */
  NO_HIGHLIGHT_CLASSES: ["no-highlight", "nohighlight"],
  SHELL_COMMAND_REGEX:
    /(?<=(?:(?<![\s\S])|[^\\\s][ \t]*\n|\n\n|[|;&(][ \t]*|\$\([ \t]*)[ \t]*)(?!(?:if|then|else|elif|fi|for|while|until|do|done|case|esac|function|in|select|time)\b)[A-Za-z_][\w.+-]*(?=[ \t\n;|&)]|$)/,
  /** A shell command's flag: `-x`, `-LsSf` or `--long-name`, after whitespace. */
  SHELL_FLAG_REGEX: /(?<=[ \t])--?[A-Za-z0-9][\w-]*/,
  /** The highlight.js language that also marks a shell command's name and flags. */
  SHELL_LANGUAGE: "bash",

  TEXT_LANGUAGE_PREFIX_REGEX: /^text:/,
  TRIM_LEADING_PADDING_REGEX: /^(?:[ \t]*\n)+/,

  TRIM_TRAILING_PADDING_REGEX: /(?:\n[ \t]*)+$/,
} as const;

export const FILE_PATH_SEPARATOR_REGEX = /[\\/]/;

// Separates a file name from its extension, e.g. the '.' in `cover.png`.
export const FILE_EXTENSION_SEPARATOR = ".";

export const TEXT_LANGUAGE_PREFIX_REGEX = /^text:/;

/** CSS classes applied by the markdown code-block renderer. */
export const CODE_BLOCK_CLASS = {
  ACTIONS: "code-block-actions",
  COPY_BTN: "copy-code-btn",
  HEADER: "code-block-header",
  /** highlight.js's class on a highlighted code element. */
  HLJS: "hljs",
  LANGUAGE: "code-language",
  PREVIEW_BTN: "preview-code-btn",
  RELATIVE: "relative",
  SCROLL_CONTAINER: "code-block-scroll-container",
  WRAPPER: "code-block-wrapper",
} as const;
