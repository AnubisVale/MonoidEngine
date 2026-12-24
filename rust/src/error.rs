//! Typed error hierarchy for MonoidEngine built with thiserror.
//!
//! Every subsystem exposes a focused error enum that converts cleanly into the
//! top-level EngineError (aliased as MonoidError) via #[from].

use std::any::Any;
use std::panic::{catch_unwind, UnwindSafe};
use std::path::PathBuf;
use thiserror::Error;

use crate::ecs::Entity;
use crate::render_graph::ResourceId;

/// Errors originating from the ECS world, hierarchy, or component reflection.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum EcsError {
    #[error("entity {:?} is dead or has an invalid generation", .0)]
    DeadEntity(Entity),

    #[error("entity {:?} cannot be parented to itself", .0)]
    SelfParent(Entity),

    #[error(
        "parenting {:?} under {:?} would introduce a hierarchy cycle",
        child,
        parent
    )]
    ParentCycle { child: Entity, parent: Entity },

    #[error("entity {:?} is missing required component '{component}'", entity)]
    MissingComponent {
        entity: Entity,
        component: &'static str,
    },

    #[error("component '{component}' has no field at index {field_idx}")]
    InvalidField {
        component: &'static str,
        field_idx: u8,
    },

    #[error("field '{component}.{field}' is read-only")]
    ReadOnlyField {
        component: &'static str,
        field: &'static str,
    },

    #[error("invalid value for '{field}': {reason}")]
    InvalidValue { field: &'static str, reason: String },
}

/// Errors originating from collider validation or physics queries.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum PhysicsError {
    #[error("invalid {shape} collider: {detail}")]
    InvalidShape { shape: &'static str, detail: String },

    #[error("GJK/EPA encountered a degenerate simplex")]
    DegenerateSimplex,

    #[error("collision layer mask must be non-zero")]
    InvalidLayerMask,

    #[error("entity {:?} has no collider attached", .0)]
    MissingCollider(Entity),
}

/// Errors originating from render graph compilation and validation.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum RenderGraphError {
    #[error("render graph cycle detected involving passes: {involved:?}")]
    CycleDetected { involved: Vec<&'static str> },

    #[error("render graph references unknown resource {0:?}")]
    UnknownResource(ResourceId),

    #[error("render graph has no passes")]
    EmptyGraph,
}

/// Errors originating from the wgpu renderer and native surface lifecycle.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum RendererError {
    #[error("native window pointer was null")]
    NullNativeWindow,

    #[error("failed to create wgpu surface: {0}")]
    SurfaceCreation(String),

    #[error("no compatible GPU adapter found: {0}")]
    NoAdapter(String),

    #[error("failed to request wgpu device: {0}")]
    DeviceRequest(String),

    #[error("surface reported zero supported swapchain formats")]
    NoSurfaceFormats,

    #[error("surface acquire failed: {0}")]
    SurfaceAcquire(String),

    #[error("render graph compilation failed: {0}")]
    RenderGraph(#[from] RenderGraphError),
}

/// Errors originating from the structured logging and crash-dump subsystem.
#[derive(Debug, Error)]
pub enum LoggingError {
    #[error("failed to create log directory '{}': {source}", path.display())]
    CreateDir {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("failed to open log file '{}': {source}", path.display())]
    OpenLogFile {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("failed to write log data: {source}")]
    WriteLog {
        #[source]
        source: std::io::Error,
    },

    #[error("global logger has already been initialized by another crate")]
    AlreadyInitialized,
}

/// Top-level error type for MonoidEngine.
#[derive(Debug, Error)]
pub enum EngineError {
    #[error("ECS error: {0}")]
    Ecs(#[from] EcsError),

    #[error("physics error: {0}")]
    Physics(#[from] PhysicsError),

    #[error("render graph error: {0}")]
    RenderGraph(#[from] RenderGraphError),

    #[error("renderer error: {0}")]
    Renderer(#[from] RendererError),

    #[error("logging error: {0}")]
    Logging(#[from] LoggingError),

    #[error("failed to spawn engine thread: {0}")]
    ThreadSpawn(#[source] std::io::Error),

    #[error("caught panic in '{context}': {message}")]
    Panic {
        context: &'static str,
        message: String,
    },
}

/// Convenience alias for the top-level engine error.
pub type MonoidError = EngineError;

/// Convenience result alias for fallible engine operations.
pub type MonoidResult<T> = Result<T, EngineError>;

/// Extract a human-readable message from a boxed panic payload.
pub fn extract_panic_message(payload: &(dyn Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "non-string panic payload".to_string()
    }
}

/// Execute f inside catch_unwind, converting any panic into EngineError::Panic.
pub fn catch_panic<T>(
    context: &'static str,
    f: impl FnOnce() -> T + UnwindSafe,
) -> MonoidResult<T> {
    catch_unwind(f).map_err(|payload| {
        let message = extract_panic_message(payload.as_ref());
        EngineError::Panic { context, message }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::error::Error;

    #[test]
    fn ecs_error_display_and_into_engine_error() {
        let e = Entity {
            index: 3,
            generation: 1,
        };
        let parent = Entity {
            index: 7,
            generation: 2,
        };
        let cases: Vec<EcsError> = vec![
            EcsError::DeadEntity(e),
            EcsError::SelfParent(e),
            EcsError::ParentCycle { child: e, parent },
            EcsError::MissingComponent {
                entity: e,
                component: "Transform",
            },
            EcsError::InvalidField {
                component: "Camera",
                field_idx: 9,
            },
            EcsError::ReadOnlyField {
                component: "LocomotionController",
                field: "grounded",
            },
            EcsError::InvalidValue {
                field: "fov_deg",
                reason: "must be finite".into(),
            },
        ];
        for err in cases {
            let msg = err.to_string();
            assert!(!msg.is_empty());
            let top: MonoidError = err.into();
            assert!(top.to_string().contains("ECS error:"));
            assert!(top.source().is_some());
        }
    }

    #[test]
    fn physics_renderer_graph_logging_error_conversions() {
        let p: MonoidError = PhysicsError::InvalidShape {
            shape: "Box",
            detail: "negative half_extents".into(),
        }
        .into();
        assert!(p.to_string().contains("Box"));
        let p2: MonoidError = PhysicsError::DegenerateSimplex.into();
        assert!(p2.to_string().contains("degenerate simplex"));
        let p3: MonoidError = PhysicsError::InvalidLayerMask.into();
        assert!(p3.to_string().contains("layer mask"));
        let p4: MonoidError = PhysicsError::MissingCollider(Entity::NULL).into();
        assert!(p4.to_string().contains("no collider"));

        let rg = RenderGraphError::CycleDetected {
            involved: vec!["a", "b"],
        };
        let re: RendererError = rg.clone().into();
        assert!(re.to_string().contains("cycle"));
        let top_rg: MonoidError = rg.into();
        assert!(top_rg.to_string().contains("render graph error"));

        let r_cases: Vec<RendererError> = vec![
            RendererError::NullNativeWindow,
            RendererError::SurfaceCreation("bad handle".into()),
            RendererError::NoAdapter("vulkan missing".into()),
            RendererError::DeviceRequest("oom".into()),
            RendererError::NoSurfaceFormats,
            RendererError::SurfaceAcquire("timeout".into()),
        ];
        for r in r_cases {
            let top: MonoidError = r.into();
            assert!(top.to_string().contains("renderer error:"));
        }

        let io_err = std::io::Error::new(std::io::ErrorKind::PermissionDenied, "denied");
        let l1: MonoidError = LoggingError::CreateDir {
            path: PathBuf::from("/no"),
            source: io_err,
        }
        .into();
        assert!(l1.to_string().contains("/no"));
        let io_err2 = std::io::Error::new(std::io::ErrorKind::NotFound, "missing");
        let l2 = LoggingError::OpenLogFile {
            path: PathBuf::from("/no/monoid.log"),
            source: io_err2,
        };
        assert!(l2.to_string().contains("monoid.log"));
        let io_err3 = std::io::Error::new(std::io::ErrorKind::BrokenPipe, "pipe");
        let l3 = LoggingError::WriteLog { source: io_err3 };
        assert!(l3.source().is_some());
        let l4 = LoggingError::AlreadyInitialized;
        assert!(l4.to_string().contains("already been initialized"));

        let ts = EngineError::ThreadSpawn(std::io::Error::new(std::io::ErrorKind::Other, "spawn"));
        assert!(ts.to_string().contains("spawn"));
    }

    #[test]
    fn catch_panic_handles_ok_str_string_and_unknown_payloads() {
        assert_eq!(catch_panic("ok_ctx", || 42).unwrap(), 42);

        let err_str = catch_panic("str_ctx", || panic!("boom str")).unwrap_err();
        assert!(err_str.to_string().contains("str_ctx"));
        assert!(err_str.to_string().contains("boom str"));

        let err_string = catch_panic("string_ctx", || panic!("boom {}", 99)).unwrap_err();
        assert!(err_string.to_string().contains("boom 99"));

        let err_other = catch_panic("other_ctx", || std::panic::panic_any(12345u32)).unwrap_err();
        assert!(err_other.to_string().contains("non-string panic payload"));
    }
}
