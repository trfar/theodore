//! One key identity and one spelling for it.
//!
//! A [`Key`] is built from a terminal event or from notation, and both paths
//! normalize. Parsing and printing read the same tables, so
//! `Key::parse(k.notation()) == Ok(k)` holds for every `Key`.

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

/// Canonical names only. Other spellings users may type go in
/// [`NAME_ALIASES`].
const NAMED_KEYS: &[(&str, KeyCode)] = &[
    ("CR", KeyCode::Enter),
    ("Esc", KeyCode::Esc),
    ("BS", KeyCode::Backspace),
    ("Del", KeyCode::Delete),
    ("Tab", KeyCode::Tab),
    ("Space", KeyCode::Char(' ')),
    ("Up", KeyCode::Up),
    ("Down", KeyCode::Down),
    ("Left", KeyCode::Left),
    ("Right", KeyCode::Right),
    ("Home", KeyCode::Home),
    ("End", KeyCode::End),
    ("PageUp", KeyCode::PageUp),
    ("PageDown", KeyCode::PageDown),
    ("Insert", KeyCode::Insert),
];

/// Read on the way in, never printed. Each target must be a name in
/// [`NAMED_KEYS`].
const NAME_ALIASES: &[(&str, &str)] = &[
    ("Enter", "CR"),
    ("Return", "CR"),
    ("Escape", "Esc"),
    ("Backspace", "BS"),
    ("Delete", "Del"),
];

/// Canonical prefixes, in the order [`Key::notation`] prints them.
const MODIFIERS: &[(&str, KeyModifiers)] = &[
    ("C-", KeyModifiers::CONTROL),
    ("M-", KeyModifiers::ALT),
    ("S-", KeyModifiers::SHIFT),
];

const MODIFIER_ALIASES: &[(&str, KeyModifiers)] = &[
    ("ctrl-", KeyModifiers::CONTROL),
    ("alt-", KeyModifiers::ALT),
    ("a-", KeyModifiers::ALT),
    ("shift-", KeyModifiers::SHIFT),
];

/// A press carrying `SUPER`, `HYPER` or `META` has no spelling, so it is not a
/// [`Key`].
const NAMEABLE_MODIFIERS: KeyModifiers = KeyModifiers::CONTROL
    .union(KeyModifiers::ALT)
    .union(KeyModifiers::SHIFT);

/// Kitty reports past F12, and `<F13>` is valid vim notation.
const MAX_FUNCTION_KEY: u8 = 24;

const PASTE_NAME: &str = "Paste";
const PASTE_MODIFIERS_ERR: &str = "<Paste> takes no modifiers";

/// Bracketed paste, bound like a key so a plugin can take pastes the way it
/// takes keys. [`Key::from_event`] refuses `Null`, so no keypress is ever this.
pub const PASTE: Key = Key {
    code: KeyCode::Null,
    modifiers: KeyModifiers::NONE,
};

/// Keys the host answers before it looks at any binding, because quit and
/// suspend have to work whatever a plugin is doing. A binding on one could
/// never fire, so `theodore.keymap.set` and a window's `keys` refuse them. The
/// host, the keymap and the windows all read this one list, so they cannot
/// drift apart.
pub const RESERVED_KEYS: [Key; 2] = [
    Key {
        code: KeyCode::Char('c'),
        modifiers: KeyModifiers::CONTROL,
    },
    Key {
        code: KeyCode::Char('z'),
        modifiers: KeyModifiers::CONTROL,
    },
];

/// Every bracketed spelling the key lint measures a typo against, with the
/// key it names. Several spellings can name one key (`<S-a>` and `<S-A>` are
/// both `A`), so the lint suggests the key's notation, not the spelling that
/// matched.
pub(crate) fn candidate_spellings() -> Vec<(String, Key)> {
    let names: Vec<String> = NAMED_KEYS
        .iter()
        .map(|(name, _)| (*name).to_owned())
        .chain((1..=MAX_FUNCTION_KEY).map(|n| format!("F{n}")))
        .chain(('a'..='z').map(String::from))
        .chain(('0'..='9').map(String::from))
        .collect();
    let prefixes = ["", "C-", "M-", "S-", "C-M-", "C-S-", "M-S-", "C-M-S-"];
    prefixes
        .iter()
        .flat_map(|prefix| names.iter().map(move |name| format!("<{prefix}{name}>")))
        .filter_map(|spelling| Key::parse(&spelling).ok().map(|key| (spelling, key)))
        .collect()
}

/// A keypress as plugins see it.
///
/// Not a wrapped [`KeyEvent`], because crossterm's equality also compares
/// `kind` and `state`, and two presses of the same key should be equal
/// whatever the terminal put there. `Copy` like `KeyEvent` itself.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Key {
    code: KeyCode,
    modifiers: KeyModifiers,
}

impl Key {
    /// `None` when no notation names {event}: media keys, bare modifiers, and
    /// anything carrying a modifier notation cannot spell.
    pub fn from_event(event: KeyEvent) -> Option<Self> {
        if !NAMEABLE_MODIFIERS.contains(event.modifiers) {
            return None;
        }
        let key = Self::new(event.code, event.modifiers);
        name_of(key.code).is_some().then_some(key)
    }

    /// Reads vim notation: `<C-n>`, `<S-Tab>`, `<Space>`, `<F13>`, `a`.
    pub fn parse(lhs: &str) -> Result<Self, String> {
        let s = lhs.trim();
        if s.is_empty() {
            return Err("empty key notation".into());
        }

        if s.len() > 2 && s.starts_with('<') && s.ends_with('>') {
            let (modifiers, name) = strip_modifiers(&s[1..s.len() - 1]);
            if name.eq_ignore_ascii_case(PASTE_NAME) {
                return match modifiers.is_empty() {
                    true => Ok(PASTE),
                    false => Err(PASTE_MODIFIERS_ERR.into()),
                };
            }
            return Ok(Self::new(code_of(name)?, modifiers));
        }

        let mut chars = s.chars();
        match (chars.next(), chars.next()) {
            (Some(c), None) => Ok(Self::new(KeyCode::Char(c), KeyModifiers::NONE)),
            _ => Err(format!("invalid key notation: {s}")),
        }
    }

    /// The one spelling of this key, which [`Key::parse`] reads back into it.
    pub fn notation(&self) -> String {
        if *self == PASTE {
            return format!("<{PASTE_NAME}>");
        }
        let name = name_of(self.code).unwrap_or_default();
        if self.modifiers.is_empty() && name.chars().count() == 1 {
            return name;
        }
        let mut out = String::from("<");
        for (prefix, bits) in MODIFIERS {
            if self.modifiers.contains(*bits) {
                out.push_str(prefix);
            }
        }
        out.push_str(&name);
        out.push('>');
        out
    }

    pub fn code(&self) -> KeyCode {
        self.code
    }

    pub fn modifiers(&self) -> KeyModifiers {
        self.modifiers
    }

    pub fn is_reserved(&self) -> bool {
        RESERVED_KEYS.contains(self)
    }

    /// Whether the chat input takes this key as text: a paste, or a char
    /// without control or alt. Normalizing already folded shift into the char.
    pub fn types_text(&self) -> bool {
        *self == PASTE
            || matches!(self.code, KeyCode::Char(_))
                && !self
                    .modifiers
                    .intersects(KeyModifiers::CONTROL | KeyModifiers::ALT)
    }

    fn new(code: KeyCode, modifiers: KeyModifiers) -> Self {
        let (code, modifiers) = normalize(code, modifiers);
        Self { code, modifiers }
    }
}

impl From<Key> for KeyEvent {
    /// Lets the UI keep matching on [`KeyEvent`] while still seeing the
    /// normalized key a plugin sees.
    fn from(key: Key) -> Self {
        KeyEvent::new(key.code, key.modifiers)
    }
}

/// Whether the host answers {key} itself, whatever any plugin bound.
pub fn is_reserved(key: KeyEvent) -> bool {
    Key::from_event(key).is_some_and(|k| k.is_reserved())
}

/// Settles the places where terminals disagree with each other and with
/// notation. Both constructors run it, so a spelling and the press it names
/// always end up as the same key. It is idempotent, so running it twice is
/// harmless.
///
/// 1. `(Tab, SHIFT)` and `(BackTab, _)` both become `(BackTab, SHIFT)`. We
///    push the kitty flags, so a kitty terminal reports Shift+Tab as
///    `Tab + SHIFT` while every other one sends `CSI Z`, which is `BackTab`.
/// 2. With `CONTROL`, a letter is lowercase and shift stays a bit, like vim:
///    `<C-N>` is `<C-n>`, but `<C-S-n>` is its own key.
/// 3. Without `CONTROL`, the letter's case is the shift, so the bit goes:
///    `<S-a>`, `<S-A>`, `A` and a terminal's `A + SHIFT` are all `A`.
/// 4. Without `CONTROL` or `ALT`, the char is the text the key typed, which
///    already holds the shift, so a caseless char drops the bit too. Windows
///    sends Shift+1 as `! + SHIFT` and every other terminal as `!`, and
///    both are `!`. `<S-Space>` is `<Space>`. With `ALT` it keeps the bit:
///    `<M-S-1>`.
fn normalize(code: KeyCode, mut modifiers: KeyModifiers) -> (KeyCode, KeyModifiers) {
    let mut code = match code {
        KeyCode::Tab if modifiers.contains(KeyModifiers::SHIFT) => KeyCode::BackTab,
        other => other,
    };
    if code == KeyCode::BackTab {
        modifiers |= KeyModifiers::SHIFT;
    }
    if let KeyCode::Char(c) = code {
        if modifiers.contains(KeyModifiers::CONTROL) {
            code = KeyCode::Char(single(c.to_lowercase()).unwrap_or(c));
        } else if modifiers.contains(KeyModifiers::SHIFT) {
            if let Some(upper) = shifted(c) {
                code = KeyCode::Char(upper);
                modifiers.remove(KeyModifiers::SHIFT);
            } else if !modifiers.contains(KeyModifiers::ALT) {
                modifiers.remove(KeyModifiers::SHIFT);
            }
        }
    }
    (code, modifiers)
}

/// {c} with shift applied, when it has case. `ß` uppercases to two chars, so
/// it counts as caseless.
fn shifted(c: char) -> Option<char> {
    if c.is_uppercase() {
        return Some(c);
    }
    c.is_lowercase().then(|| single(c.to_uppercase())).flatten()
}

fn single(mut chars: impl Iterator<Item = char>) -> Option<char> {
    let first = chars.next()?;
    chars.next().is_none().then_some(first)
}

/// `BackTab` is named `Tab`, because normalization already gave it the
/// `SHIFT` that prints as `S-`.
fn name_of(code: KeyCode) -> Option<String> {
    let code = if code == KeyCode::BackTab {
        KeyCode::Tab
    } else {
        code
    };
    if let Some((name, _)) = NAMED_KEYS.iter().find(|(_, c)| *c == code) {
        return Some((*name).to_owned());
    }
    match code {
        KeyCode::Char(c) => Some(c.to_string()),
        KeyCode::F(n @ 1..=MAX_FUNCTION_KEY) => Some(format!("F{n}")),
        _ => None,
    }
}

fn strip_modifiers(inner: &str) -> (KeyModifiers, &str) {
    let mut modifiers = KeyModifiers::NONE;
    let mut rest = inner;
    'strip: loop {
        for (prefix, bits) in MODIFIERS.iter().chain(MODIFIER_ALIASES) {
            if rest.len() > prefix.len()
                && rest
                    .get(..prefix.len())
                    .is_some_and(|head| head.eq_ignore_ascii_case(prefix))
            {
                modifiers |= *bits;
                rest = &rest[prefix.len()..];
                continue 'strip;
            }
        }
        return (modifiers, rest);
    }
}

fn code_of(name: &str) -> Result<KeyCode, String> {
    let canonical = NAME_ALIASES
        .iter()
        .find(|(alias, _)| alias.eq_ignore_ascii_case(name))
        .map_or(name, |(_, target)| target);
    if let Some((_, code)) = NAMED_KEYS
        .iter()
        .find(|(n, _)| n.eq_ignore_ascii_case(canonical))
    {
        return Ok(*code);
    }

    let mut chars = name.chars();
    if let (Some(c), None) = (chars.next(), chars.next()) {
        return Ok(KeyCode::Char(c));
    }

    if let Some(number) = name.strip_prefix(['f', 'F'])
        && let Ok(n) = number.parse::<u8>()
    {
        return match n {
            1..=MAX_FUNCTION_KEY => Ok(KeyCode::F(n)),
            _ => Err(format!("function key out of range: {name}")),
        };
    }

    Err(format!("unknown key: {name}"))
}
