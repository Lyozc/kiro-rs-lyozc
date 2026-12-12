//! Opt-in API body observations, stored separately from trace summaries.

use axum::{
    Json,
    extract::{Path, Query, State},
    http::StatusCode,
    response::{IntoResponse, Response},
};
use rusqlite::{Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use serde_json::json;

use super::{AdminState, TraceStore};

const OBSERVATION_TTL_SECS: i64 = 86400;
const ORDINARY_OBSERVATION: &str = "json_type(metadata, '$.refusal') IS NOT 'object'";
const REFUSAL_OBSERVATION: &str = "json_type(metadata, '$.refusal') IS 'object'";

pub const BODY_LIMIT: usize = 256 * 1024;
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
}

pub(super) fn init_observations(conn: &Connection) -> rusqlite::Result<ObservationConfig> {
    conn.execute_batch(
        &format!("CREATE TABLE IF NOT EXISTS observation_settings (id INTEGER PRIMARY KEY, config TEXT NOT NULL);
         CREATE TABLE IF NOT EXISTS request_observations (
           id TEXT PRIMARY KEY, ts_epoch INTEGER NOT NULL, key_id INTEGER NOT NULL,
           metadata TEXT NOT NULL, request_body TEXT NOT NULL, response_body TEXT NOT NULL DEFAULT ''
         );
         CREATE INDEX IF NOT EXISTS idx_observations_time ON request_observations(ts_epoch);
         CREATE INDEX IF NOT EXISTS idx_ordinary_observations_time
           ON request_observations(ts_epoch) WHERE {ORDINARY_OBSERVATION};"),
    )?;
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
        let mut conn = self.conn.lock();
        let tx = conn.transaction()?;
        let now = chrono::Utc::now();
        let ts_epoch = chrono::DateTime::parse_from_rfc3339(&summary.ts)
            .map_or(now.timestamp(), |ts| ts.timestamp());
        tx.execute(
            "INSERT INTO request_observations(id,ts_epoch,key_id,metadata,request_body,response_body)
             VALUES(?1,?2,?3,?4,?5,?6)
             ON CONFLICT(id) DO UPDATE SET metadata=excluded.metadata, response_body=excluded.response_body",
            rusqlite::params![
                summary.id,
                ts_epoch,
                summary.key_id,
                json!(summary).to_string(),
                request_body,
                response_body
            ],
        )?;
        if summary.refusal.is_none() {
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
                    "SELECT metadata,request_body,response_body FROM request_observations
                     WHERE id=?1 AND (ts_epoch>=?2 OR {REFUSAL_OBSERVATION})"
                ),
                rusqlite::params![id, chrono::Utc::now().timestamp() - OBSERVATION_TTL_SECS],
                |row| {
                    Ok(ObservationDetail {
                        summary: parse_metadata(&row.get::<_, String>(0)?)?,
                        request_body: row.get(1)?,
                        response_body: row.get(2)?,
                    })
                },
            )
            .optional()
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
}
