//! Opt-in API body observations, stored separately from trace summaries.

use axum::{
    Json,
    extract::{Path, Query, State},
    http::StatusCode,
    response::{IntoResponse, Response},
};
use rusqlite::{Connection, OptionalExtension, types::{Value as SqlValue, ValueRef}};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::io::{Read, Write};

use super::{AdminState, TraceStore};

const OBSERVATION_TTL_SECS: i64 = 86400;
const ORDINARY_OBSERVATION: &str = "json_type(metadata, '$.refusal') IS NOT 'object'";
const REFUSAL_OBSERVATION: &str = "json_type(metadata, '$.refusal') IS 'object'";

pub const BODY_LIMIT: usize = 256 * 1024;
/// 拒答记录在剥离 base64 二进制后的文本保留上限（4 MiB，足以容纳完整 1M 文本上下文）
pub const REFUSAL_REQUEST_LIMIT: usize = 4 * 1024 * 1024;
/// 拒答上游思考/正文诊断片段的单字段上限
pub const REFUSAL_DIAGNOSTIC_TEXT_LIMIT: usize = 64 * 1024;
const COMPRESS_THRESHOLD: usize = 1024;
const MAX_DECOMPRESSED_BYTES: u64 = 16 * 1024 * 1024;
const RECORD_LIMIT: usize = 500;

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ObservationConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub key_id: Option<u64>,
    #[serde(default)]
    pub auto_log_refusals: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FeatureLabel {
    pub name: String,
    pub heuristic: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ObservedRefusal {
    pub trace_id: String,
    pub model: String,
    pub detail: String,
    pub credential_id: Option<u64>,
    pub endpoint: Option<String>,
    pub upstream_status: Option<u16>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upstream_model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upstream_thinking_chars: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub redacted_media_count: Option<usize>,
}

/// 拒答自动回退后，若回退模型再次拒答时记录的二次拒答诊断详情
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct FallbackRefusalDiagnostics {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub credential_id: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upstream_status: Option<u16>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upstream_model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upstream_thinking: Option<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub upstream_thinking_truncated: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upstream_text: Option<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub upstream_text_truncated: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upstream_raw_event: Option<serde_json::Value>,
}

/// 拒答记录的上游诊断详情（单独列存库，仅在展开详情时读取，避免拖慢列表轮询）
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct RefusalDiagnostics {
    /// 实际发往上游的映射后模型 ID
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upstream_model: Option<String>,
    /// 上游在拒答轮次中输出的思考内容（含被客户端隐藏/抑制的 thinking）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upstream_thinking: Option<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub upstream_thinking_truncated: bool,
    /// 上游在拒答轮次中输出的原始可见正文（不受外层 identity_guard / 回退改写影响）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upstream_text: Option<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub upstream_text_truncated: bool,
    /// 上游原始拒答元数据 JSON（如 metadataEvent 或 CreateResponse incomplete_details 原始快照）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upstream_raw_event: Option<serde_json::Value>,
    /// 请求正文中被替换为摘要占位的内联 base64 图片/文件数量
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub redacted_media_count: Option<usize>,
    /// 剥离 base64 后保存的请求文本字节数
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stored_request_bytes: Option<usize>,
    /// 若触发了拒答自动回退且回退模型也再次拒答，保留回退轮次的完整上游诊断
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fallback_refusal: Option<FallbackRefusalDiagnostics>,
}

impl RefusalDiagnostics {
    pub fn is_empty(&self) -> bool {
        self.upstream_model.is_none()
            && self.upstream_thinking.is_none()
            && self.upstream_text.is_none()
            && self.upstream_raw_event.is_none()
            && self.redacted_media_count.is_none()
            && self.stored_request_bytes.is_none()
            && self.fallback_refusal.is_none()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ObservationSummary {
    pub id: String,
    pub ts: String,
    pub key_id: u64,
    pub path: String,
    pub model: Option<String>,
    pub labels: Vec<FeatureLabel>,
    pub state: String,
    pub status_code: Option<u16>,
    pub content_type: Option<String>,
    pub duration_ms: u64,
    pub request_bytes: usize,
    pub request_truncated: bool,
    pub response_bytes: usize,
    pub response_truncated: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refusal: Option<ObservedRefusal>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ObservationDetail {
    #[serde(flatten)]
    pub summary: ObservationSummary,
    pub request_body: String,
    pub response_body: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refusal_diagnostics: Option<RefusalDiagnostics>,
}

fn encode_stored_body(text: &str, compress: bool) -> SqlValue {
    if compress && text.len() >= COMPRESS_THRESHOLD {
        let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
        if encoder.write_all(text.as_bytes()).is_ok()
            && let Ok(compressed) = encoder.finish()
            && compressed.len() < text.len()
        {
            return SqlValue::Blob(compressed);
        }
    }
    SqlValue::Text(text.to_owned())
}

fn decode_stored_body(value: ValueRef<'_>) -> rusqlite::Result<String> {
    match value {
        ValueRef::Null => Ok(String::new()),
        ValueRef::Text(bytes) => Ok(String::from_utf8_lossy(bytes).into_owned()),
        ValueRef::Blob(bytes) => {
            if bytes.starts_with(&[0x1f, 0x8b]) {
                let decoder = flate2::read::GzDecoder::new(bytes);
                let mut limited = decoder.take(MAX_DECOMPRESSED_BYTES);
                let mut out = Vec::new();
                if limited.read_to_end(&mut out).is_ok() {
                    return Ok(String::from_utf8_lossy(&out).into_owned());
                }
            }
            Ok(String::from_utf8_lossy(bytes).into_owned())
        }
        _ => Ok(String::new()),
    }
}

pub(super) fn init_observations(conn: &Connection) -> rusqlite::Result<ObservationConfig> {
    conn.execute_batch(
        &format!("CREATE TABLE IF NOT EXISTS observation_settings (id INTEGER PRIMARY KEY, config TEXT NOT NULL);
         CREATE TABLE IF NOT EXISTS request_observations (
           id TEXT PRIMARY KEY, ts_epoch INTEGER NOT NULL, key_id INTEGER NOT NULL,
           metadata TEXT NOT NULL, request_body TEXT NOT NULL, response_body TEXT NOT NULL DEFAULT '',
           refusal_diagnostics TEXT
         );
         CREATE INDEX IF NOT EXISTS idx_observations_time ON request_observations(ts_epoch);
         CREATE INDEX IF NOT EXISTS idx_ordinary_observations_time
           ON request_observations(ts_epoch) WHERE {ORDINARY_OBSERVATION};"),
    )?;
    // 旧库幂等补齐 refusal_diagnostics 列
    let has_diagnostics_col = {
        let mut stmt = conn.prepare("PRAGMA table_info(request_observations)")?;
        let names = stmt
            .query_map([], |row| row.get::<_, String>(1))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        names.iter().any(|name| name == "refusal_diagnostics")
    };
    if !has_diagnostics_col {
        conn.execute(
            "ALTER TABLE request_observations ADD COLUMN refusal_diagnostics TEXT",
            [],
        )?;
    }
    // A process restart cannot leave old requests labelled as still running.
    conn.execute(
        &format!(
            "UPDATE request_observations SET metadata=json_set(metadata, '$.state', 'interrupted')
             WHERE {ORDINARY_OBSERVATION} AND json_extract(metadata, '$.state') = 'running'"
        ),
        [],
    )?;
    let saved: Option<String> = conn
        .query_row(
            "SELECT config FROM observation_settings WHERE id = 1",
            [],
            |row| row.get(0),
        )
        .optional()?;
    Ok(saved
        .and_then(|text| serde_json::from_str(&text).ok())
        .unwrap_or_default())
}

pub(super) fn cleanup_expired_observations(conn: &Connection, now: i64) -> rusqlite::Result<usize> {
    conn.execute(
        &format!("DELETE FROM request_observations WHERE {ORDINARY_OBSERVATION} AND ts_epoch < ?1"),
        [now - OBSERVATION_TTL_SECS],
    )
}

fn parse_metadata(value: &str) -> rusqlite::Result<ObservationSummary> {
    serde_json::from_str(value).map_err(|error| {
        rusqlite::Error::FromSqlConversionFailure(0, rusqlite::types::Type::Text, Box::new(error))
    })
}

impl TraceStore {
    pub fn observation_config(&self) -> ObservationConfig {
        self.observation_config.read().clone()
    }

    pub fn set_observation_config(&self, config: ObservationConfig) -> rusqlite::Result<()> {
        let conn = self.conn.lock();
        conn.execute(
            "INSERT INTO observation_settings(id,config) VALUES(1,?1)
             ON CONFLICT(id) DO UPDATE SET config=excluded.config",
            [json!(config).to_string()],
        )?;
        *self.observation_config.write() = config;
        Ok(())
    }

    pub fn begin_observation(
        &self,
        summary: &ObservationSummary,
        body: &str,
    ) -> rusqlite::Result<()> {
        self.insert_observation(summary, body, "")
    }

    pub(crate) fn insert_observation(
        &self,
        summary: &ObservationSummary,
        request_body: &str,
        response_body: &str,
    ) -> rusqlite::Result<()> {
        self.insert_observation_with_diagnostics(summary, request_body, response_body, None)
    }

    pub(crate) fn insert_observation_with_diagnostics(
        &self,
        summary: &ObservationSummary,
        request_body: &str,
        response_body: &str,
        diagnostics: Option<&RefusalDiagnostics>,
    ) -> rusqlite::Result<()> {
        let mut conn = self.conn.lock();
        let tx = conn.transaction()?;
        let now = chrono::Utc::now();
        let ts_epoch = chrono::DateTime::parse_from_rfc3339(&summary.ts)
            .map_or(now.timestamp(), |ts| ts.timestamp());
        let is_refusal = summary.refusal.is_some();
        let stored_request = encode_stored_body(request_body, is_refusal);
        let stored_response = encode_stored_body(response_body, is_refusal);
        let stored_diagnostics = diagnostics
            .filter(|d| !d.is_empty())
            .and_then(|d| serde_json::to_string(d).ok())
            .map(|text| encode_stored_body(&text, true))
            .unwrap_or(SqlValue::Null);
        tx.execute(
            "INSERT INTO request_observations(id,ts_epoch,key_id,metadata,request_body,response_body,refusal_diagnostics)
             VALUES(?1,?2,?3,?4,?5,?6,?7)
             ON CONFLICT(id) DO UPDATE SET
               metadata=excluded.metadata,
               request_body=excluded.request_body,
               response_body=excluded.response_body,
               refusal_diagnostics=excluded.refusal_diagnostics",
            rusqlite::params![
                summary.id,
                ts_epoch,
                summary.key_id,
                json!(summary).to_string(),
                stored_request,
                stored_response,
                stored_diagnostics,
            ],
        )?;
        if !is_refusal {
            cleanup_expired_observations(&tx, now.timestamp())?;
            tx.execute(
                &format!(
                    "DELETE FROM request_observations WHERE rowid IN (
                       SELECT rowid FROM request_observations WHERE {ORDINARY_OBSERVATION}
                       ORDER BY ts_epoch DESC, rowid DESC LIMIT -1 OFFSET ?1
                     )"
                ),
                [RECORD_LIMIT as i64],
            )?;
        }
        tx.commit()
    }

    pub fn finish_observation(
        &self,
        summary: &ObservationSummary,
        body: &str,
    ) -> rusqlite::Result<()> {
        self.conn.lock().execute(
            "UPDATE request_observations SET metadata=?1,response_body=?2 WHERE id=?3",
            rusqlite::params![json!(summary).to_string(), body, summary.id],
        )?;
        Ok(())
    }

    pub fn list_observations(
        &self,
        key_id: Option<u64>,
        only_refusal: bool,
        limit: usize,
        offset: usize,
    ) -> rusqlite::Result<(Vec<ObservationSummary>, usize)> {
        let conn = self.conn.lock();
        let cutoff = chrono::Utc::now().timestamp() - OBSERVATION_TTL_SECS;
        let filter = format!(
            "WHERE (?1 IS NULL OR key_id=?1)
               AND ({REFUSAL_OBSERVATION} OR (NOT ?3 AND ts_epoch>=?2))"
        );
        let total: i64 = conn.query_row(
            &format!("SELECT COUNT(*) FROM request_observations {filter}"),
            rusqlite::params![key_id, cutoff, only_refusal],
            |row| row.get(0),
        )?;
        let mut statement = conn.prepare(
            &format!("SELECT metadata FROM request_observations {filter}
                     ORDER BY rowid DESC LIMIT ?4 OFFSET ?5"),
        )?;
        let records = statement
            .query_map(
                rusqlite::params![
                    key_id,
                    cutoff,
                    only_refusal,
                    limit.clamp(1, 100) as i64,
                    i64::try_from(offset).unwrap_or(i64::MAX)
                ],
                |row| parse_metadata(&row.get::<_, String>(0)?),
            )?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok((records, total as usize))
    }

    pub fn observation_detail(&self, id: &str) -> rusqlite::Result<Option<ObservationDetail>> {
        self.conn
            .lock()
            .query_row(
                &format!(
                    "SELECT metadata,request_body,response_body,refusal_diagnostics FROM request_observations
                     WHERE id=?1 AND (ts_epoch>=?2 OR {REFUSAL_OBSERVATION})"
                ),
                rusqlite::params![id, chrono::Utc::now().timestamp() - OBSERVATION_TTL_SECS],
                |row| {
                    let diag_raw = decode_stored_body(row.get_ref(3)?)?;
                    let refusal_diagnostics = if diag_raw.is_empty() {
                        None
                    } else {
                        serde_json::from_str::<RefusalDiagnostics>(&diag_raw).ok()
                    };
                    Ok(ObservationDetail {
                        summary: parse_metadata(&row.get::<_, String>(0)?)?,
                        request_body: decode_stored_body(row.get_ref(1)?)?,
                        response_body: decode_stored_body(row.get_ref(2)?)?,
                        refusal_diagnostics,
                    })
                },
            )
            .optional()
    }

    pub fn delete_observation(&self, id: &str) -> rusqlite::Result<bool> {
        let deleted = self
            .conn
            .lock()
            .execute("DELETE FROM request_observations WHERE id=?1", [id])?;
        Ok(deleted > 0)
    }
}

pub async fn get_config(State(state): State<AdminState>) -> Json<ObservationConfig> {
    Json(state.trace_store.observation_config())
}

pub async fn set_config(
    State(state): State<AdminState>,
    Json(config): Json<ObservationConfig>,
) -> Response {
    let valid_key = config.key_id.is_some_and(|id| {
        id != 0 && state.client_keys.list().iter().any(|key| key.id == id)
    });
    if config.enabled && !valid_key {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": "请先选择检测专用客户端 Key"})),
        )
            .into_response();
    }
    match state.trace_store.set_observation_config(config.clone()) {
        Ok(()) => Json(config).into_response(),
        Err(error) => {
            tracing::warn!("保存内容观察配置失败: {}", error);
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"error":"保存观察配置失败"})),
            )
                .into_response()
        }
    }
}

#[derive(Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ObservationQuery {
    key_id: Option<u64>,
    #[serde(default)]
    only_refusal: bool,
    limit: Option<usize>,
    offset: Option<usize>,
}

pub async fn list(
    State(state): State<AdminState>,
    Query(query): Query<ObservationQuery>,
) -> Response {
    match state.trace_store.list_observations(
        query.key_id,
        query.only_refusal,
        query.limit.unwrap_or(25),
        query.offset.unwrap_or(0),
    ) {
        Ok((records, total)) => Json(json!({"records": records, "total": total})).into_response(),
        Err(error) => {
            tracing::warn!("查询内容观察失败: {}", error);
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"error":"读取观察记录失败"})),
            )
                .into_response()
        }
    }
}

pub async fn detail(State(state): State<AdminState>, Path(id): Path<String>) -> Response {
    match state.trace_store.observation_detail(&id) {
        Ok(Some(record)) => Json(record).into_response(),
        Ok(None) => (
            StatusCode::NOT_FOUND,
            Json(json!({"error":"记录不存在或已过期"})),
        )
            .into_response(),
        Err(error) => {
            tracing::warn!("读取内容观察详情失败: {}", error);
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"error":"读取观察详情失败"})),
            )
                .into_response()
        }
    }
}

pub async fn delete(State(state): State<AdminState>, Path(id): Path<String>) -> Response {
    match state.trace_store.delete_observation(&id) {
        Ok(true) => Json(json!({"deleted": true})).into_response(),
        Ok(false) => (
            StatusCode::NOT_FOUND,
            Json(json!({"error":"记录不存在"})),
        )
            .into_response(),
        Err(error) => {
            tracing::warn!("删除内容观察记录失败: {}", error);
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"error":"删除观察记录失败"})),
            )
                .into_response()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn summary(id: usize, key_id: u64) -> ObservationSummary {
        ObservationSummary {
            id: id.to_string(),
            ts: chrono::Utc::now().to_rfc3339(),
            key_id,
            path: "/v1/messages".into(),
            model: Some("test".into()),
            labels: vec![],
            state: "running".into(),
            status_code: None,
            content_type: None,
            duration_ms: 0,
            request_bytes: 2,
            request_truncated: false,
            response_bytes: 0,
            response_truncated: false,
            refusal: None,
        }
    }

    #[test]
    fn observation_store_bounds_and_filters_records_without_returning_bodies_in_list() {
        let store = TraceStore::open_in_memory().unwrap();
        assert!(!store.observation_config().enabled);
        for id in 0..502 {
            store
                .begin_observation(&summary(id, (id % 2 + 1) as u64), "{\"secret\":true}")
                .unwrap();
        }
        let (records, total) = store.list_observations(None, false, 9999, 0).unwrap();
        assert_eq!(total, 500);
        assert_eq!(records.len(), 100);
        assert_eq!(records[0].id, "501");
        assert!(!json!(records).to_string().contains("secret"));
        let (filtered, total) = store.list_observations(Some(2), false, 10, 0).unwrap();
        assert_eq!(total, 250);
        assert!(filtered.iter().all(|item| item.key_id == 2));
        assert!(store.observation_detail("0").unwrap().is_none());
        assert_eq!(
            store
                .observation_detail("501")
                .unwrap()
                .unwrap()
                .request_body,
            "{\"secret\":true}"
        );
        assert!(store.observation_detail("' OR 1=1 --").unwrap().is_none());
    }

    #[test]
    fn refusal_observations_survive_cleanup_and_are_pageable_beyond_old_limit() {
        let store = TraceStore::open_in_memory().unwrap();
        let mut record = summary(0, 7);
        record.ts = (chrono::Utc::now() - chrono::Duration::days(2)).to_rfc3339();
        // An in-flight observation may be pruned before the refusal arrives.
        store.begin_observation(&record, "{}").unwrap();
        assert!(store.observation_detail("0").unwrap().is_none());
        record.state = "complete".into();
        record.refusal = Some(ObservedRefusal {
            trace_id: "trace".into(),
            model: "test".into(),
            detail: "CONTENT_FILTERED".into(),
            credential_id: Some(1),
            endpoint: Some("fixture".into()),
            upstream_status: Some(200),
            upstream_model: None,
            upstream_thinking_chars: None,
            redacted_media_count: None,
        });
        store.insert_observation(&record, "{\"user\":\"example\"}", "{\"stop_reason\":\"refusal\"}").unwrap();
        // Seed a large retained history in a single statement.
        store.conn.lock().execute(
            "WITH RECURSIVE ids(n) AS (
                 VALUES(1) UNION ALL SELECT n+1 FROM ids WHERE n < 10001
             )
             INSERT INTO request_observations(id,ts_epoch,key_id,metadata,request_body)
             SELECT 'refusal-' || n, ts_epoch, key_id,
                    json_set(metadata, '$.id', 'refusal-' || n), request_body
             FROM ids CROSS JOIN request_observations WHERE id='0'",
            [],
        ).unwrap();
        for id in 1..=502 {
            store.begin_observation(&summary(id, 7), "{}").unwrap();
        }
        store.cleanup();

        assert_eq!(store.list_observations(Some(7), false, 1, 0).unwrap().1, 10502);
        let (last_page, total) = store.list_observations(Some(7), true, 25, 10001).unwrap();
        assert_eq!(total, 10002);
        assert_eq!(last_page.len(), 1);
        assert_eq!(last_page[0].id, "0");
        let detail = store.observation_detail("0").unwrap().unwrap();
        assert_eq!(detail.request_body, "{\"user\":\"example\"}");
        assert_eq!(detail.response_body, "{\"stop_reason\":\"refusal\"}");
        assert!(store.observation_detail("1").unwrap().is_none());
    }

    #[test]
    fn observation_settings_persist_and_old_records_expire() {
        let conn = Connection::open_in_memory().unwrap();
        init_observations(&conn).unwrap();
        let config = ObservationConfig {
            enabled: true,
            key_id: Some(7),
            auto_log_refusals: true,
        };
        conn.execute(
            "INSERT INTO observation_settings(id,config) VALUES(1,?1)",
            [json!(config).to_string()],
        )
        .unwrap();
        let restored = init_observations(&conn).unwrap();
        assert!(restored.enabled);
        assert_eq!(restored.key_id, Some(7));
        assert!(restored.auto_log_refusals);
        let store = TraceStore::open_in_memory().unwrap();
        store.begin_observation(&summary(1, 7), "{}").unwrap();
        store
            .conn
            .lock()
            .execute(
                "UPDATE request_observations SET ts_epoch=?1",
                [chrono::Utc::now().timestamp() - 90000],
            )
            .unwrap();
        assert_eq!(store.list_observations(None, false, 10, 0).unwrap().1, 0);
        assert!(store.observation_detail("1").unwrap().is_none());
        store.cleanup();
        let rows: i64 = store
            .conn
            .lock()
            .query_row("SELECT COUNT(*) FROM request_observations", [], |row| {
                row.get(0)
            })
            .unwrap();
        assert_eq!(rows, 0);
    }

    #[test]
    fn refusal_observation_gzip_storage_migration_diagnostics_and_delete() {
        // 1. 模拟旧库（缺少 refusal_diagnostics 列且正文为纯 TEXT），确认幂等迁移与兼容读取
        let conn = Connection::open_in_memory().unwrap();
        conn.execute_batch(
            "CREATE TABLE observation_settings (id INTEGER PRIMARY KEY, config TEXT NOT NULL);
             CREATE TABLE request_observations (
               id TEXT PRIMARY KEY, ts_epoch INTEGER NOT NULL, key_id INTEGER NOT NULL,
               metadata TEXT NOT NULL, request_body TEXT NOT NULL, response_body TEXT NOT NULL DEFAULT ''
             );",
        )
        .unwrap();
        let legacy = summary(99, 1);
        conn.execute(
            "INSERT INTO request_observations(id,ts_epoch,key_id,metadata,request_body,response_body)
             VALUES('legacy-1', ?1, 1, ?2, '{\"legacy\":true}', 'ok')",
            rusqlite::params![chrono::Utc::now().timestamp(), json!(legacy).to_string()],
        )
        .unwrap();
        init_observations(&conn).unwrap();
        init_observations(&conn).unwrap();

        let store = TraceStore::open_in_memory().unwrap();
        let large_text = format!(
            "{{\"system\":\"{}\",\"messages\":[{{\"role\":\"user\",\"content\":\"FINAL_TRIGGER\"}}]}}",
            "x".repeat(320 * 1024)
        );
        let mut record = summary(100, 3);
        record.state = "complete".into();
        record.request_bytes = large_text.len();
        record.refusal = Some(ObservedRefusal {
            trace_id: "trace-gzip".into(),
            model: "claude-opus-5".into(),
            detail: "CONTENT_FILTERED".into(),
            credential_id: Some(12),
            endpoint: Some("create_response".into()),
            upstream_status: Some(200),
            upstream_model: Some("claude-opus-5.0".into()),
            upstream_thinking_chars: Some(24),
            redacted_media_count: Some(2),
        });
        let diag = RefusalDiagnostics {
            upstream_model: Some("claude-opus-5.0".into()),
            upstream_thinking: Some("secret internal reasoning".into()),
            upstream_thinking_truncated: false,
            upstream_text: Some("The selected model cannot continue.".into()),
            upstream_text_truncated: false,
            upstream_raw_event: Some(json!({"stopReason":"CONTENT_FILTERED","createResponseDiagnostic":{"id":"resp_1"}})),
            redacted_media_count: Some(2),
            stored_request_bytes: Some(large_text.len()),
            fallback_refusal: None,
        };
        store
            .insert_observation_with_diagnostics(&record, &large_text, "sse-body", Some(&diag))
            .unwrap();

        // 大文本拒答请求应以 gzip BLOB 形式压缩存储，体积远小于原文
        let (col_type, blob_len): (String, i64) = store
            .conn
            .lock()
            .query_row(
                "SELECT typeof(request_body), length(request_body) FROM request_observations WHERE id='100'",
                [],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .unwrap();
        assert_eq!(col_type, "blob");
        assert!((blob_len as usize) < large_text.len() / 10);

        // 列表轮询不包含大段思考正文
        let (listed, total) = store.list_observations(None, true, 10, 0).unwrap();
        assert_eq!(total, 1);
        assert!(!json!(listed).to_string().contains("secret internal reasoning"));

        // 详情完整解压并还原诊断对象
        let detail = store.observation_detail("100").unwrap().unwrap();
        assert_eq!(detail.request_body, large_text);
        assert_eq!(detail.response_body, "sse-body");
        assert_eq!(detail.refusal_diagnostics, Some(diag));

        // 删除接口幂等
        assert!(store.delete_observation("100").unwrap());
        assert!(!store.delete_observation("100").unwrap());
        assert!(store.observation_detail("100").unwrap().is_none());
    }
}
