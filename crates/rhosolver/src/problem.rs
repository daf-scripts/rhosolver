//! The problem model and its input document.
//!
//! The solver reads one *extraction document* per problem: the JSON an
//! extractor writes for one elliptic-curve key. Of that document it takes
//! exactly eight things — the label `extraction.id` and the seven integers
//! `extraction.fields.{p, a, b, gx, gy, kx, ky}` — and ignores everything
//! else (provenance, layout, the extractor's own verdicts), so the
//! extractor can grow without the solver noticing.
//!
//! Each field is an object holding the value as `dec` (decimal), `hex`
//! (hexadecimal, `0x` optional), or both; when both are present they must
//! agree. The subgroup order is not part of the document: the solver
//! derives it (see [`crate::Prepared::prepare`]).

use serde::{Deserialize, Serialize};

use crate::error::Error;
use crate::num::{self, Wide};

/// An affine coordinate pair as decimal/hex strings.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct XY {
    /// X coordinate.
    pub x: String,
    /// Y coordinate.
    pub y: String,
}

/// The walk mode; `Auto` is the default unless `--plain` or the per-problem
/// field says otherwise.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// The plain walk.
    Plain,
    /// The automorphism-class walk.
    Auto,
}

impl Mode {
    /// `true` for [`Mode::Auto`] — the CLI-flag-shaped predicate.
    #[must_use]
    pub const fn wants_auto(self) -> bool {
        matches!(self, Self::Auto)
    }
}

/// One ECDLP problem. A document supplies `id` and the seven integers
/// ([`Problem::from_document_json`]); `n`, `factors`, `mode` and `seed` are
/// overrides for callers that build a problem in code, and a document
/// never sets them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Problem {
    /// Optional label; defaults to `problem-N` in results and logs.
    pub id: Option<String>,
    /// The field modulus.
    pub p: String,
    /// Curve coefficient `a`.
    pub a: String,
    /// Curve coefficient `b`.
    pub b: String,
    /// The generator.
    pub g: XY,
    /// The public key `K = kG` whose discrete log is wanted.
    pub k: XY,
    /// The order of `G`. Optional: absent, the solver derives the exact
    /// order at load (CM group order, then descent through its prime
    /// factors against `G`) — only on `y^2 = x^3 + x` over
    /// `p = 1 (mod 4)`, and only when the order fits 64 bits. Present, it
    /// is proved, never trusted: it must annihilate `G`, and on that same
    /// curve class it must divide the derived group order.
    pub n: Option<String>,
    /// Optional repetition-encoded factor list of `n`.
    pub factors: Option<Vec<String>>,
    /// Per-problem mode; overrides the caller's default.
    pub mode: Option<Mode>,
    /// Per-problem seed; overrides the caller's default.
    pub seed: Option<u64>,
}

/// One integer of the document: decimal, hexadecimal, or both.
#[derive(Deserialize)]
struct FieldDoc {
    #[serde(default)]
    dec: Option<String>,
    #[serde(default)]
    hex: Option<String>,
}

/// `extraction.fields`: the seven integers the solver reads. Any other
/// field of the map is ignored.
#[derive(Deserialize)]
struct FieldsDoc {
    p: FieldDoc,
    a: FieldDoc,
    b: FieldDoc,
    gx: FieldDoc,
    gy: FieldDoc,
    kx: FieldDoc,
    ky: FieldDoc,
}

/// `extraction`: the label and the field map.
#[derive(Deserialize)]
struct ExtractionDoc {
    #[serde(default)]
    id: Option<String>,
    fields: FieldsDoc,
}

/// The document root.
#[derive(Deserialize)]
struct Document {
    extraction: ExtractionDoc,
}

/// One form of one field as an integer; `text` must hold at least a digit.
fn parse_form(name: &str, form: &str, text: &str) -> crate::Result<Wide> {
    let trimmed = text.trim();
    let (digits, parsed) = if form == "hex" {
        let body = trimmed
            .strip_prefix("0x")
            .or_else(|| trimmed.strip_prefix("0X"))
            .unwrap_or(trimmed);
        (body, num::parse_hex_any(trimmed))
    } else {
        (trimmed, num::parse_dec(trimmed))
    };
    let refuse = |why: &str| Error::Parse {
        detail: format!("field `extraction.fields.{name}.{form}`: {why}: `{text}`"),
    };
    if digits.is_empty() {
        return Err(refuse("empty"));
    }
    parsed.map_err(|lex| match lex {
        num::LexError::BadDigit => refuse(if form == "hex" {
            "not a hexadecimal integer"
        } else {
            "not a decimal integer"
        }),
        num::LexError::Overflow => refuse("exceeds 512 bits"),
    })
}

/// The value of one field in canonical decimal: `dec`, `hex`, or both —
/// and when both, the same integer.
fn field_value(name: &str, field: &FieldDoc) -> crate::Result<String> {
    let dec = field
        .dec
        .as_deref()
        .map(|text| parse_form(name, "dec", text))
        .transpose()?;
    let hex = field
        .hex
        .as_deref()
        .map(|text| parse_form(name, "hex", text))
        .transpose()?;
    let value = match (dec, hex) {
        (Some(from_dec), Some(from_hex)) => {
            if !num::eq_wide(&from_dec, &from_hex) {
                return Err(Error::Parse {
                    detail: format!(
                        "field `extraction.fields.{name}`: `dec` and `hex` are different integers"
                    ),
                });
            }
            from_dec
        }
        (Some(value), None) | (None, Some(value)) => value,
        (None, None) => {
            return Err(Error::Parse {
                detail: format!(
                    "field `extraction.fields.{name}`: neither `dec` nor `hex` is present"
                ),
            });
        }
    };
    Ok(num::to_dec(&value))
}

impl Problem {
    /// Parses an extraction document: `extraction.id` (optional) and
    /// `extraction.fields.{p, a, b, gx, gy, kx, ky}`, each as `dec`, `hex`
    /// or both. Everything else in the document is ignored. The returned
    /// problem carries the integers in canonical decimal and no order — the
    /// order is derived when the problem is prepared.
    ///
    /// # Errors
    ///
    /// [`Error::Parse`] for malformed JSON, a missing `extraction`, `fields`
    /// or field, a field with neither form, a form that is not an integer
    /// below `2^512`, or `dec` and `hex` that disagree.
    pub fn from_document_json(text: &str) -> crate::Result<Self> {
        let doc: Document = serde_json::from_str(text).map_err(|err| Error::Parse {
            detail: err.to_string(),
        })?;
        let fields = &doc.extraction.fields;
        Ok(Self {
            id: doc.extraction.id,
            p: field_value("p", &fields.p)?,
            a: field_value("a", &fields.a)?,
            b: field_value("b", &fields.b)?,
            g: XY {
                x: field_value("gx", &fields.gx)?,
                y: field_value("gy", &fields.gy)?,
            },
            k: XY {
                x: field_value("kx", &fields.kx)?,
                y: field_value("ky", &fields.ky)?,
            },
            n: None,
            factors: None,
            mode: None,
            seed: None,
        })
    }
}
