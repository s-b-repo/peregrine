use std::sync::Arc;

use axum::extract::{rejection::JsonRejection, Request, State};
use axum::http::{header, StatusCode};
use axum::middleware::Next;
use axum::response::Response;
use axum::Json;

use crate::{header_utf8, ApiError};

pub(super) async fn authorize(
    State(key): State<Option<Arc<str>>>,
    request: Request,
    next: Next,
) -> Result<Response, ApiError> {
    if let Some(want) = key {
        let got = request
            .headers()
            .get(header::AUTHORIZATION)
            .and_then(header_utf8)
            .and_then(bearer_token);
        if !got.is_some_and(|token| constant_time_eq(token.as_bytes(), want.as_bytes())) {
            return Err(ApiError::new(
                StatusCode::UNAUTHORIZED,
                "invalid_request_error",
                "missing or invalid API key",
            ));
        }
    }
    Ok(next.run(request).await)
}

/// The token of an `Authorization: Bearer <token>` header value: scheme
/// matched case-insensitively, leading whitespace on the token trimmed.
/// Anything else (no space, another scheme) is `None` — rejected as
/// unauthenticated by the caller, never partially matched.
fn bearer_token(value: &str) -> Option<&str> {
    let (scheme, token) = value.split_once(' ')?;
    if scheme.eq_ignore_ascii_case("bearer") {
        Some(token.trim_start())
    } else {
        None
    }
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

pub(super) fn json_body<T>(body: Result<Json<T>, JsonRejection>) -> Result<T, ApiError> {
    body.map(|Json(value)| value)
        .map_err(|error| ApiError::new(error.status(), "invalid_request_error", error.body_text()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bearer_token_accepts_only_bearer_scheme() {
        assert_eq!(bearer_token("Bearer abc"), Some("abc"));
        assert_eq!(bearer_token("bearer abc"), Some("abc"));
        assert_eq!(bearer_token("BEARER  abc"), Some("abc"));
        assert_eq!(bearer_token("Basic abc"), None);
        assert_eq!(bearer_token("Bearer"), None);
        assert_eq!(bearer_token("abc"), None);
        assert_eq!(bearer_token(""), None);
        // Trailing content stays part of the token (and will fail the
        // constant-time comparison) rather than being silently truncated.
        assert_eq!(bearer_token("Bearer a b"), Some("a b"));
    }

    #[test]
    fn constant_time_eq_agrees_with_slice_equality() {
        for (a, b, want) in [
            (&b"secret"[..], &b"secret"[..], true),
            (&b"secret"[..], &b"secreu"[..], false),
            (&b"secret"[..], &b"secre"[..], false),
            (&b""[..], &b""[..], true),
            (&b""[..], &b"x"[..], false),
            (&b"\x00\xff"[..], &b"\x00\xff"[..], true),
            (&b"\x00\xff"[..], &b"\x00\xfe"[..], false),
        ] {
            assert_eq!(constant_time_eq(a, b), want, "{a:?} vs {b:?}");
            assert_eq!(a == b, want, "oracle mismatch on {a:?} vs {b:?}");
        }
    }
}
