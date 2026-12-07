//! HTTP plumbing shared by the provider adapters: retries, timeouts and
//! server-sent events.

use std::io::{BufRead, BufReader, Read};
use std::time::Duration;

use neo_protocol::{AgentError, Result};
use serde_json::Value;

/// Default per-attempt timeout for a non-streaming request.
pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(300);
/// Default number of retries for retryable failures (AGT-08).
pub const DEFAULT_RETRIES: u32 = 4;
/// Longest single backoff sleep.
const MAX_BACKOFF: Duration = Duration::from_secs(30);

/// A blocking HTTP client with retry and SSE support.
#[derive(Clone, Debug)]
pub struct Http {
    client: reqwest::blocking::Client,
    retries: u32,
    timeout: Duration,
}

/// One server-sent event payload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SseEvent {
    /// Value of the `event:` field, when the server sends one.
    pub name: Option<String>,
    /// The concatenated `data:` payload.
    pub data: String,
}

impl Http {
    pub fn new(timeout: Duration, retries: u32) -> Result<Self> {
        let client = reqwest::blocking::Client::builder()
            .connect_timeout(Duration::from_secs(15))
            .user_agent(concat!("neollmagent/", env!("CARGO_PKG_VERSION")))
            .build()
            .map_err(|error| AgentError::provider(format!("cannot build HTTP client: {error}")))?;
        Ok(Self {
            client,
            retries,
            timeout,
        })
    }

    /// POST a JSON body and parse a JSON reply, retrying retryable failures.
    pub fn post_json(
        &self,
        url: &str,
        headers: &[(String, String)],
        body: &Value,
    ) -> Result<Value> {
        let mut attempt = 0;
        loop {
            let mut request = self
                .client
                .post(url)
                .timeout(self.timeout)
                .header("content-type", "application/json");
            for (name, value) in headers {
                request = request.header(name, value);
            }

            match request.json(body).send() {
                Ok(response) => {
                    let status = response.status();
                    if status.is_success() {
                        let text = response.text().map_err(|error| {
                            AgentError::provider(format!("cannot read the reply: {error}"))
                        })?;
                        return serde_json::from_str(&text).map_err(|error| {
                            AgentError::provider(format!(
                                "provider returned invalid JSON: {error}: {}",
                                neo_protocol::truncate_middle(&text, 400)
                            ))
                        });
                    }

                    let retry_after = retry_after(response.headers());
                    let text = response.text().unwrap_or_default();
                    let error = status_error(status.as_u16(), &text);
                    if attempt < self.retries && is_retryable(status.as_u16()) {
                        sleep_for(attempt, retry_after);
                        attempt += 1;
                        continue;
                    }
                    return Err(error);
                }
                Err(error) => {
                    let retryable = error.is_timeout() || error.is_connect() || error.is_request();
                    if attempt < self.retries && retryable {
                        sleep_for(attempt, None);
                        attempt += 1;
                        continue;
                    }
                    return Err(AgentError::provider(format!("request failed: {error}"))
                        .retryable());
                }
            }
        }
    }

    /// POST a JSON body and return an event stream.
    pub fn post_stream(
        &self,
        url: &str,
        headers: &[(String, String)],
        body: &Value,
    ) -> Result<SseReader> {
        let mut attempt = 0;
        loop {
            let mut request = self
                .client
                .post(url)
                .timeout(self.timeout)
                .header("content-type", "application/json")
                .header("accept", "text/event-stream");
            for (name, value) in headers {
                request = request.header(name, value);
            }

            match request.json(body).send() {
                Ok(response) => {
                    let status = response.status();
                    if status.is_success() {
                        return Ok(SseReader::new(Box::new(response)));
                    }
                    let retry_after = retry_after(response.headers());
                    let text = response.text().unwrap_or_default();
                    let error = status_error(status.as_u16(), &text);
                    if attempt < self.retries && is_retryable(status.as_u16()) {
                        sleep_for(attempt, retry_after);
                        attempt += 1;
                        continue;
                    }
                    return Err(error);
                }
                Err(error) => {
                    let retryable = error.is_timeout() || error.is_connect() || error.is_request();
                    if attempt < self.retries && retryable {
                        sleep_for(attempt, None);
                        attempt += 1;
                        continue;
                    }
                    return Err(AgentError::provider(format!("request failed: {error}"))
                        .retryable());
                }
            }
        }
    }
}

/// Incremental SSE reader.
pub struct SseReader {
    reader: BufReader<Box<dyn Read + Send>>,
}

impl SseReader {
    fn new(reader: Box<dyn Read + Send>) -> Self {
        Self {
            reader: BufReader::new(reader),
        }
    }

    /// Read the next event, or `None` at end of stream.
    pub fn next_event(&mut self) -> Result<Option<SseEvent>> {
        let mut name = None;
        let mut data = String::new();
        let mut line = String::new();

        loop {
            line.clear();
            let read = self
                .reader
                .read_line(&mut line)
                .map_err(|error| AgentError::provider(format!("stream read failed: {error}")))?;
            if read == 0 {
                return if data.is_empty() {
                    Ok(None)
                } else {
                    Ok(Some(SseEvent { name, data }))
                };
            }

            let trimmed = line.trim_end_matches(['\r', '\n']);
            if trimmed.is_empty() {
                if data.is_empty() && name.is_none() {
                    continue;
                }
                return Ok(Some(SseEvent { name, data }));
            }
            if trimmed.starts_with(':') {
                continue;
            }
            if let Some(rest) = trimmed.strip_prefix("event:") {
                name = Some(rest.trim().to_string());
            } else if let Some(rest) = trimmed.strip_prefix("data:") {
                if !data.is_empty() {
                    data.push('\n');
                }
                data.push_str(rest.strip_prefix(' ').unwrap_or(rest));
            }
        }
    }
}

fn is_retryable(status: u16) -> bool {
    status == 408 || status == 409 || status == 425 || status == 429 || status >= 500
}

fn retry_after(headers: &reqwest::header::HeaderMap) -> Option<Duration> {
    headers
        .get(reqwest::header::RETRY_AFTER)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.trim().parse::<u64>().ok())
        .map(Duration::from_secs)
}

/// Backoff with jitter-free exponential growth: 0.5s, 1s, 2s, 4s…
fn sleep_for(attempt: u32, retry_after: Option<Duration>) {
    let delay = retry_after.unwrap_or_else(|| {
        let millis = 500u64.saturating_mul(1 << attempt.min(6));
        Duration::from_millis(millis)
    });
    std::thread::sleep(delay.min(MAX_BACKOFF));
}

fn status_error(status: u16, body: &str) -> AgentError {
    let detail = neo_protocol::truncate_middle(body.trim(), 600);
    if status == 401 || status == 403 {
        return AgentError::provider(format!(
            "authentication failed (HTTP {status}): {detail}. \
             Set the provider API key or run `neo login`."
        ));
    }
    if status == 404 {
        return AgentError::provider(format!(
            "endpoint or model not found (HTTP 404): {detail}"
        ));
    }
    let error = AgentError::provider(format!("provider returned HTTP {status}: {detail}"));
    if is_retryable(status) {
        error.retryable()
    } else {
        error
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reader(text: &'static str) -> SseReader {
        SseReader::new(Box::new(std::io::Cursor::new(text)))
    }

    #[test]
    fn parses_events_with_and_without_names() {
        let mut stream = reader("data: {\"a\":1}\n\nevent: ping\ndata:  two\n\n");
        let first = stream.next_event().unwrap().unwrap();
        assert_eq!(first.data, "{\"a\":1}");
        assert_eq!(first.name, None);

        let second = stream.next_event().unwrap().unwrap();
        assert_eq!(second.name.as_deref(), Some("ping"));
        assert_eq!(second.data, "two");
        assert!(stream.next_event().unwrap().is_none());
    }

    #[test]
    fn ignores_comments_and_joins_multiline_data() {
        let mut stream = reader(": keep-alive\n\ndata: a\ndata: b\n\n");
        let event = stream.next_event().unwrap().unwrap();
        assert_eq!(event.data, "a\nb");
    }

    #[test]
    fn classifies_retryable_statuses() {
        assert!(is_retryable(429));
        assert!(is_retryable(503));
        assert!(!is_retryable(400));
        assert!(!is_retryable(401));

        let error = status_error(401, "nope");
        assert!(!error.is_retryable());
        assert!(error.message().contains("authentication failed"));
        assert!(status_error(500, "boom").is_retryable());
    }
}
