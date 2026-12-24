//! Static declarative field reflection metadata for ECS component stores.

/// Describes the UI/validation kind of a reflected component field.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FieldKind {
    Float { min: f32, max: f32 },
    Int { min: i32, max: i32 },
    Bool,
    Enum(&'static [&'static str]),
    ReadOnly,
}

impl FieldKind {
    /// True when the field should be edited with an integer/boolean keyboard rather than a float keyboard.
    #[inline]
    pub const fn is_int_like(self) -> bool {
        matches!(self, Self::Int { .. } | Self::Bool | Self::Enum(_))
    }
}

/// Static descriptor for a single reflected field on a component store.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FieldMeta {
    pub name: &'static str,
    pub kind: FieldKind,
    pub editable: bool,
}

impl FieldMeta {
    pub const fn float(name: &'static str, min: f32, max: f32) -> Self {
        Self {
            name,
            kind: FieldKind::Float { min, max },
            editable: true,
        }
    }
    pub const fn int(name: &'static str, min: i32, max: i32) -> Self {
        Self {
            name,
            kind: FieldKind::Int { min, max },
            editable: true,
        }
    }
    pub const fn boolean(name: &'static str) -> Self {
        Self {
            name,
            kind: FieldKind::Bool,
            editable: true,
        }
    }
    pub const fn enum_field(name: &'static str, variants: &'static [&'static str]) -> Self {
        Self {
            name,
            kind: FieldKind::Enum(variants),
            editable: true,
        }
    }
    pub const fn read_only(name: &'static str, kind: FieldKind) -> Self {
        Self {
            name,
            kind,
            editable: false,
        }
    }
}

/// Runtime value passed through generic reflection reads and writes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FieldValue {
    Float(f32),
    Int(i32),
}

impl FieldValue {
    #[inline]
    pub fn as_f32(self) -> f32 {
        match self {
            FieldValue::Float(v) => v,
            FieldValue::Int(v) => v as f32,
        }
    }

    #[inline]
    pub fn as_i32(self) -> i32 {
        match self {
            FieldValue::Int(v) => v,
            FieldValue::Float(v) => v.round() as i32,
        }
    }

    #[inline]
    pub fn is_finite(self) -> bool {
        match self {
            FieldValue::Float(v) => v.is_finite(),
            FieldValue::Int(_) => true,
        }
    }

    pub fn format(self) -> String {
        match self {
            FieldValue::Float(v) => format!("{v:.2}"),
            FieldValue::Int(v) => format!("{v}"),
        }
    }
}
