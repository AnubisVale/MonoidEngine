//! Declarative SoA and packed component store macros with compile-time reflection metadata.

/// Implement `ErasedStore` for any store struct that exposes `len(&self)`,
/// `dense_of(&self, Entity) -> Option<usize>`, and `remove(&mut self, Entity) -> bool`.
///
/// Supports three forms:
/// 1. Non-inspectable (empty schema):
///    `impl_erased_store!(MyStore, "MyComponent");`
/// 2. Marker component (empty schema, but visible in Inspector):
///    `impl_erased_store!(MyMarkerStore, "MyMarker", marker);`
/// 3. Reflected component with inline declarative field metadata:
///    `impl_erased_store!(MyStore, "MyComponent", reflect { ... });`
#[macro_export]
macro_rules! impl_erased_store {
    ($store:ident, $display:expr) => {
        impl $crate::ecs::ErasedStore for $store {
            fn as_any(&self) -> &dyn std::any::Any { self }
            fn as_any_mut(&mut self) -> &mut dyn std::any::Any { self }
            fn len(&self) -> usize { $store::len(self) }
            fn contains_entity(&self, e: $crate::ecs::Entity) -> bool { self.dense_of(e).is_some() }
            fn remove_entity(&mut self, e: $crate::ecs::Entity) -> bool { self.remove(e) }
            fn type_name(&self) -> &'static str { $display }
        }
    };

    ($store:ident, $display:expr, marker) => {
        impl $crate::ecs::ErasedStore for $store {
            fn as_any(&self) -> &dyn std::any::Any { self }
            fn as_any_mut(&mut self) -> &mut dyn std::any::Any { self }
            fn len(&self) -> usize { $store::len(self) }
            fn contains_entity(&self, e: $crate::ecs::Entity) -> bool { self.dense_of(e).is_some() }
            fn remove_entity(&mut self, e: $crate::ecs::Entity) -> bool { self.remove(e) }
            fn type_name(&self) -> &'static str { $display }
            fn inspectable(&self) -> bool { true }
        }
    };

    (
        $store:ident,
        $display:expr,
        reflect_table($schema:expr, $read_fn:expr, $write_fn:expr)
    ) => {
        impl $crate::ecs::ErasedStore for $store {
            fn as_any(&self) -> &dyn std::any::Any { self }
            fn as_any_mut(&mut self) -> &mut dyn std::any::Any { self }
            fn len(&self) -> usize { $store::len(self) }
            fn contains_entity(&self, e: $crate::ecs::Entity) -> bool { self.dense_of(e).is_some() }
            fn remove_entity(&mut self, e: $crate::ecs::Entity) -> bool { self.remove(e) }
            fn type_name(&self) -> &'static str { $display }
            fn field_schema(&self) -> &'static [$crate::ecs::FieldMeta] { $schema }
            fn read_field(&self, entity: $crate::ecs::Entity, field_idx: u8) -> Option<$crate::ecs::FieldValue> {
                let d = self.dense_of(entity)?;
                let f: fn(&$store, usize, u8) -> Option<$crate::ecs::FieldValue> = $read_fn;
                f(self, d, field_idx)
            }
            fn write_field(
                &mut self,
                entity: $crate::ecs::Entity,
                field_idx: u8,
                value: $crate::ecs::FieldValue,
            ) -> Result<(), $crate::error::EcsError> {
                if !value.is_finite() {
                    return Err($crate::error::EcsError::InvalidValue {
                        field: "field_value",
                        reason: "value must be finite".into(),
                    });
                }
                let schema = $schema;
                let Some(meta) = schema.get(field_idx as usize) else {
                    return Err($crate::error::EcsError::InvalidField {
                        component: $display,
                        field_idx,
                    });
                };
                if !meta.editable {
                    return Err($crate::error::EcsError::ReadOnlyField {
                        component: $display,
                        field: meta.name,
                    });
                }
                let Some(d) = self.dense_of(entity) else {
                    return Err($crate::error::EcsError::MissingComponent {
                        entity,
                        component: $display,
                    });
                };
                let f: fn(&mut $store, usize, u8, $crate::ecs::FieldValue) -> bool = $write_fn;
                if f(self, d, field_idx, value) {
                    Ok(())
                } else {
                    Err($crate::error::EcsError::InvalidField {
                        component: $display,
                        field_idx,
                    })
                }
            }
        }
    };

    (
        $store:ident,
        $display:expr,
        reflect {
            $( $entry:tt )*
        }
    ) => {
        $crate::__impl_erased_store_reflect!(@parse $store, $display, [], [], [], $( $entry )*);
    };
}

/// Internal TT-muncher for declarative `reflect { ... }` field metadata blocks.
#[doc(hidden)]
#[macro_export]
macro_rules! __impl_erased_store_reflect {
    // Editable field with explicit get + set closures
    (
        @parse $store:ident, $display:expr,
        [ $( $meta:expr ),* ],
        [ $( ($r_idx:expr, $r_s:ident, $r_d:ident => $r_body:expr) ),* ],
        [ $( ($w_idx:expr, $w_s:ident, $w_d:ident, $w_v:ident => $w_body:expr) ),* ],
        $label:literal : $kind:expr => get(|$gs:ident, $gd:ident| $gbody:expr), set(|$ss:ident, $sd:ident, $sv:ident| $sbody:expr) $(, $( $rest:tt )* )?
    ) => {
        $crate::__impl_erased_store_reflect!(
            @parse $store, $display,
            [ $( $meta, )* $crate::ecs::FieldMeta { name: $label, kind: $kind, editable: true } ],
            [ $( ($r_idx, $r_s, $r_d => $r_body), )* ($crate::__count_exprs!($( $meta ),*), $gs, $gd => $gbody) ],
            [ $( ($w_idx, $w_s, $w_d, $w_v => $w_body), )* ($crate::__count_exprs!($( $meta ),*), $ss, $sd, $sv => $sbody) ],
            $( $( $rest )* )?
        );
    };

    // Read-only field with get closure only
    (
        @parse $store:ident, $display:expr,
        [ $( $meta:expr ),* ],
        [ $( ($r_idx:expr, $r_s:ident, $r_d:ident => $r_body:expr) ),* ],
        [ $( ($w_idx:expr, $w_s:ident, $w_d:ident, $w_v:ident => $w_body:expr) ),* ],
        $label:literal : readonly($kind:expr) => get(|$gs:ident, $gd:ident| $gbody:expr) $(, $( $rest:tt )* )?
    ) => {
        $crate::__impl_erased_store_reflect!(
            @parse $store, $display,
            [ $( $meta, )* $crate::ecs::FieldMeta { name: $label, kind: $kind, editable: false } ],
            [ $( ($r_idx, $r_s, $r_d => $r_body), )* ($crate::__count_exprs!($( $meta ),*), $gs, $gd => $gbody) ],
            [ $( ($w_idx, $w_s, $w_d, $w_v => $w_body) ),* ],
            $( $( $rest )* )?
        );
    };

    // Terminal case: emit ErasedStore impl
    (
        @parse $store:ident, $display:expr,
        [ $( $meta:expr ),* ],
        [ $( ($r_idx:expr, $r_s:ident, $r_d:ident => $r_body:expr) ),* ],
        [ $( ($w_idx:expr, $w_s:ident, $w_d:ident, $w_v:ident => $w_body:expr) ),* ],
    ) => {
        impl $crate::ecs::ErasedStore for $store {
            fn as_any(&self) -> &dyn std::any::Any { self }
            fn as_any_mut(&mut self) -> &mut dyn std::any::Any { self }
            fn len(&self) -> usize { $store::len(self) }
            fn contains_entity(&self, e: $crate::ecs::Entity) -> bool { self.dense_of(e).is_some() }
            fn remove_entity(&mut self, e: $crate::ecs::Entity) -> bool { self.remove(e) }
            fn type_name(&self) -> &'static str { $display }
            fn field_schema(&self) -> &'static [$crate::ecs::FieldMeta] {
                const SCHEMA: &[$crate::ecs::FieldMeta] = &[ $( $meta ),* ];
                SCHEMA
            }
            fn read_field(&self, entity: $crate::ecs::Entity, field_idx: u8) -> Option<$crate::ecs::FieldValue> {
                let d = self.dense_of(entity)?;
                match field_idx as usize {
                    $(
                        x if x == $r_idx => {
                            let $r_s = self;
                            let $r_d = d;
                            Some($r_body)
                        }
                    )*
                    _ => None,
                }
            }
            fn write_field(
                &mut self,
                entity: $crate::ecs::Entity,
                field_idx: u8,
                value: $crate::ecs::FieldValue,
            ) -> Result<(), $crate::error::EcsError> {
                if !value.is_finite() {
                    return Err($crate::error::EcsError::InvalidValue {
                        field: "field_value",
                        reason: "value must be finite".into(),
                    });
                }
                let schema = self.field_schema();
                let Some(meta) = schema.get(field_idx as usize) else {
                    return Err($crate::error::EcsError::InvalidField {
                        component: $display,
                        field_idx,
                    });
                };
                if !meta.editable {
                    return Err($crate::error::EcsError::ReadOnlyField {
                        component: $display,
                        field: meta.name,
                    });
                }
                let Some(d) = self.dense_of(entity) else {
                    return Err($crate::error::EcsError::MissingComponent {
                        entity,
                        component: $display,
                    });
                };
                match field_idx as usize {
                    $(
                        x if x == $w_idx => {
                            let $w_s = self;
                            let $w_d = d;
                            let $w_v = value;
                            $w_body;
                            Ok(())
                        }
                    )*
                    _ => Err($crate::error::EcsError::ReadOnlyField {
                        component: $display,
                        field: meta.name,
                    }),
                }
            }
        }
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! __count_exprs {
    () => { 0usize };
    ($head:expr $(, $tail:expr)*) => { 1usize + $crate::__count_exprs!($($tail),*) };
}

/// Declarative sparse-set Structure-of-Arrays (SoA) component store generator.
///
/// Optionally accepts a `reflect("DisplayName") { ... }` block to auto-generate
/// `ErasedStore` reflection metadata for the generic Inspector with zero extra crates.
#[macro_export]
macro_rules! define_soa_store {
    ($store:ident, $item:ident, { $( $field:ident : $ty:ty ),+ $(,)? }) => {
        $crate::define_soa_store!(@struct_and_impl $store, $item, { $( $field : $ty ),+ });
        $crate::impl_erased_store!($store, stringify!($item));
    };

    (
        $store:ident,
        $item:ident,
        { $( $field:ident : $ty:ty ),+ $(,)? },
        reflect($display:expr) { $( $entry:tt )* }
    ) => {
        $crate::define_soa_store!(@struct_and_impl $store, $item, { $( $field : $ty ),+ });
        $crate::impl_erased_store!($store, $display, reflect { $( $entry )* });
    };

    (
        $store:ident,
        $item:ident,
        { $( $field:ident : $ty:ty ),+ $(,)? },
        reflect_table($display:expr, $schema:expr, $read_fn:expr, $write_fn:expr)
    ) => {
        $crate::define_soa_store!(@struct_and_impl $store, $item, { $( $field : $ty ),+ });
        $crate::impl_erased_store!($store, $display, reflect_table($schema, $read_fn, $write_fn));
    };

    (@struct_and_impl $store:ident, $item:ident, { $( $field:ident : $ty:ty ),+ $(,)? }) => {
        #[derive(Default, Debug)]
        pub struct $store {
            pub sparse: Vec<u32>,
            pub dense_entities: Vec<u32>,
            $( pub $field: Vec<$ty>, )+
        }
        impl $store {
            pub fn new() -> Self { Self::default() }
            pub fn len(&self) -> usize { self.dense_entities.len() }
            pub fn is_empty(&self) -> bool { self.dense_entities.is_empty() }
            #[inline]
            pub fn dense_of(&self, e: $crate::ecs::Entity) -> Option<usize> {
                $crate::ecs::sparse_lookup(&self.sparse, e.index)
            }
            pub fn get(&self, e: $crate::ecs::Entity) -> Option<$item> {
                self.dense_of(e).map(|d| $item {
                    $( $field: self.$field[d], )+
                })
            }
            pub fn insert(&mut self, e: $crate::ecs::Entity, v: $item) {
                if let Some(d) = self.dense_of(e) {
                    $( self.$field[d] = v.$field; )+
                    return;
                }
                $crate::ecs::sparse_set(&mut self.sparse, e.index, self.dense_entities.len() as u32);
                self.dense_entities.push(e.index);
                $( self.$field.push(v.$field); )+
            }
            pub fn remove(&mut self, e: $crate::ecs::Entity) -> bool {
                let d = match self.dense_of(e) { Some(d) => d, None => return false };
                self.sparse[e.index as usize] = $crate::ecs::NONE;
                let last = self.dense_entities.len() - 1;
                self.dense_entities.swap_remove(d);
                $( self.$field.swap_remove(d); )+
                if d != last {
                    self.sparse[self.dense_entities[d] as usize] = d as u32;
                }
                true
            }
        }
    };
}

/// Declarative sparse-set packed component store generator for single-struct AoS payloads.
///
/// Optionally accepts `reflect("DisplayName") { ... }` or `reflect_table(...)`.
#[macro_export]
macro_rules! define_packed_store {
    ($store:ident, $item:ident) => {
        $crate::define_packed_store!(@struct_and_impl $store, $item);
        $crate::impl_erased_store!($store, stringify!($item));
    };

    (
        $store:ident,
        $item:ident,
        reflect($display:expr) { $( $entry:tt )* }
    ) => {
        $crate::define_packed_store!(@struct_and_impl $store, $item);
        $crate::impl_erased_store!($store, $display, reflect { $( $entry )* });
    };

    (
        $store:ident,
        $item:ident,
        reflect_table($display:expr, $schema:expr, $read_fn:expr, $write_fn:expr)
    ) => {
        $crate::define_packed_store!(@struct_and_impl $store, $item);
        $crate::impl_erased_store!($store, $display, reflect_table($schema, $read_fn, $write_fn));
    };

    (@struct_and_impl $store:ident, $item:ident) => {
        #[derive(Default, Debug)]
        pub struct $store {
            pub sparse: Vec<u32>,
            pub dense_entities: Vec<u32>,
            pub data: Vec<$item>,
        }
        impl $store {
            pub fn new() -> Self { Self::default() }
            pub fn len(&self) -> usize { self.dense_entities.len() }
            pub fn is_empty(&self) -> bool { self.dense_entities.is_empty() }
            #[inline]
            pub fn dense_of(&self, e: $crate::ecs::Entity) -> Option<usize> {
                $crate::ecs::sparse_lookup(&self.sparse, e.index)
            }
            pub fn get(&self, e: $crate::ecs::Entity) -> Option<$item> {
                self.dense_of(e).map(|d| self.data[d])
            }
            pub fn insert(&mut self, e: $crate::ecs::Entity, v: $item) {
                if let Some(d) = self.dense_of(e) {
                    self.data[d] = v;
                    return;
                }
                $crate::ecs::sparse_set(&mut self.sparse, e.index, self.dense_entities.len() as u32);
                self.dense_entities.push(e.index);
                self.data.push(v);
            }
            pub fn remove(&mut self, e: $crate::ecs::Entity) -> bool {
                let d = match self.dense_of(e) { Some(d) => d, None => return false };
                self.sparse[e.index as usize] = $crate::ecs::NONE;
                let last = self.dense_entities.len() - 1;
                self.dense_entities.swap_remove(d);
                self.data.swap_remove(d);
                if d != last {
                    self.sparse[self.dense_entities[d] as usize] = d as u32;
                }
                true
            }
        }
    };
}
