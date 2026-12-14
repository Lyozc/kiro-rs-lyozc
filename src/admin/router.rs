//! Admin API 路由配置

use axum::{
    Router,
    extract::DefaultBodyLimit,
    middleware,
    routing::{delete, get, post, put},
};

use super::{
    handlers::{
        add_credential, add_proxy, apply_image_update, assign_proxies_round_robin,
        audit_suspended_credentials,
        assign_proxy_to_credential, batch_add_proxies, batch_import_credentials, check_all_proxies,
        check_proxy, check_rate_limit, check_update, clear_throttle, complete_social_login,
        complete_social_relogin, create_client_key, create_group, delete_client_key,
        delete_credential, delete_group, delete_proxy, disable_quota_exceeded, enable_overage_all,
        export_credentials, force_refresh_token, get_account_rpm_limit_config,
        get_account_throttle_config, get_all_credentials,
        get_credential_balance, get_credential_metadata_schema, get_credential_models,
        get_current_models, get_global_proxy, get_custom_models, get_custom_headers,
        get_refusal_fallback_config, set_refusal_fallback_config,
        get_api_domain, get_cache_metering_config, get_session_affinity_config,
        get_tool_compatibility_mode, set_tool_compatibility_mode,
        get_reported_input_tokens, set_reported_input_tokens,
        get_load_balancing_mode, get_log_governance_config, get_model_api_retry_config,
        get_protocol_compatibility,
        get_proxy_failover_config, get_proxy_pool, get_quota_reset_recovery_config,
        get_self_heal_config, rotate_credential_proxies, set_proxy_failover_config,
        get_update_config, list_client_keys, list_groups,
        list_traces, poll_idc_login,
        poll_idc_relogin, poll_social_login, poll_social_relogin, pull_update_image,
        reset_all_success_count, reset_client_key_stats, reset_failure_count, reset_success_count,
        rollback_image_update, rotate_client_key, set_account_rpm_limit_config,
        set_account_throttle_config, set_client_key_disabled, set_client_key_max_credits,
        set_credential_disabled, set_credential_metadata_schema, set_credential_overage,
        set_credential_load_factor, set_credential_priority, set_custom_models, set_custom_headers, set_global_proxy,
        set_load_balancing_mode, set_api_domain, set_cache_metering_config,
        set_session_affinity_config,
        set_log_governance_config, set_model_api_retry_config, set_proxy_enabled, set_quota_reset_recovery_config,
        set_protocol_compatibility,
        set_self_heal_config, set_update_config, start_idc_login, start_idc_relogin,
        start_social_login, start_social_relogin,
        stats_by_credential, stats_by_key, stats_by_model, stats_credential_activity, stats_overview,
        stats_timeseries,
        test_model,
        trace_failure_stats, trace_usage_source_stats, update_admin_key, update_client_key, update_credential, update_group,
        update_refresh_token,
        list_proxy_credentials, set_proxy_as_global, update_proxy,
    },
    middleware::{AdminState, admin_auth_middleware},
    quota_alerts::{get_alerts, test_alerts, update_alerts},
};

/// 请求体最大大小限制 (50MB)
///
/// 批量导入凭据（`POST /credentials/batch-import`）会一次性提交所有待导入条目，
/// 每条含 refreshToken / clientSecret 等长字段，条数多时 JSON body 很容易超过
/// axum 默认的 2MB 上限而被拒绝（HTTP 413）。这里与 Anthropic 路由保持一致放宽到 50MB。
const MAX_ADMIN_BODY_SIZE: usize = 50 * 1024 * 1024;

#[cfg(test)]
#[path = "cache_limit_tests.rs"]
mod cache_read_limit_tests;

/// 创建 Admin API 路由
///
/// # 端点
/// - `GET /credentials` - 获取所有凭据状态
/// - `POST /credentials` - 添加新凭据
/// - `DELETE /credentials/:id` - 删除凭据
/// - `PUT /credentials/:id` - 更新凭据可编辑字段（email、proxy 等）
/// - `POST /credentials/:id/disabled` - 设置凭据禁用状态
/// - `POST /credentials/:id/priority` - 设置凭据优先级
/// - `POST /credentials/:id/reset` - 重置失败计数
/// - `POST /credentials/:id/refresh` - 强制刷新 Token
/// - `GET /credentials/:id/balance` - 获取凭据余额
/// - `GET /config/load-balancing` - 获取负载均衡模式
/// - `PUT /config/load-balancing` - 设置负载均衡模式
///
/// # 认证
/// 需要登录API密钥认证，支持：
/// - `x-api-key` header
/// - `Authorization: Bearer <token>` header
pub fn create_admin_router(state: AdminState) -> Router {
    // 需要登录API密钥认证的路由
    let authenticated = Router::new()
        .merge(super::costs::router())
        .route("/config/quota-alerts", get(get_alerts).put(update_alerts))
        .route("/config/quota-alerts/test", post(test_alerts))
        .route(
            "/config/request-observation",
            get(super::observations::get_config).put(super::observations::set_config),
        )
        .route("/observations", get(super::observations::list))
        .route(
            "/observations/{id}",
            get(super::observations::detail).delete(super::observations::delete),
        )
        .route(
            "/credentials",
            get(get_all_credentials).post(add_credential),
        )
        .route("/credentials/export", get(export_credentials))
        .route(
            "/credentials/{id}",
            delete(delete_credential).put(update_credential),
        )
        .route("/credentials/{id}/disabled", post(set_credential_disabled))
        .route("/credentials/{id}/priority", post(set_credential_priority))
        .route(
            "/credentials/{id}/load-factor",
            post(set_credential_load_factor),
        )
        .route("/credentials/{id}/reset", post(reset_failure_count))
        .route("/credentials/{id}/clear-throttle", post(clear_throttle))
        .route("/credentials/{id}/reset-stats", post(reset_success_count))
        .route("/credentials/reset-stats", post(reset_all_success_count))
        .route("/credentials/batch-import", post(batch_import_credentials))
        .route(
            "/credentials/disable-quota-exceeded",
            post(disable_quota_exceeded),
        )
        .route(
            "/credentials/audit-suspended",
            post(audit_suspended_credentials),
        )
        .route("/credentials/overage/enable-all", post(enable_overage_all))
        .route("/credentials/{id}/overage", post(set_credential_overage))
        .route("/credentials/{id}/refresh", post(force_refresh_token))
        .route("/credentials/{id}/refresh-token", put(update_refresh_token))
        .route("/credentials/{id}/balance", get(get_credential_balance))
        .route("/credentials/{id}/models", get(get_credential_models))
        .route("/models", get(get_current_models))
        .route("/models/test", post(test_model))
        .route("/credentials/{id}/proxy", post(assign_proxy_to_credential))
        .route("/proxy-pool", get(get_proxy_pool).post(add_proxy))
        .route("/proxy-pool/batch", post(batch_add_proxies))
        .route("/proxy-pool/check-all", post(check_all_proxies))
        .route("/proxy-pool/rotate", post(rotate_credential_proxies))
        .route(
            "/proxy-pool/assign-round-robin",
            post(assign_proxies_round_robin),
        )
        .route("/proxy-pool/{id}", delete(delete_proxy).put(update_proxy))
        .route("/proxy-pool/{id}/enabled", post(set_proxy_enabled))
        .route("/proxy-pool/{id}/check", post(check_proxy))
        .route("/proxy-pool/{id}/credentials", get(list_proxy_credentials))
        .route("/proxy-pool/{id}/set-global", post(set_proxy_as_global))
        .route(
            "/config/load-balancing",
            get(get_load_balancing_mode).put(set_load_balancing_mode),
        )
        .route(
            "/config/api-domain",
            get(get_api_domain).put(set_api_domain),
        )
        .route(
            "/config/tool-compatibility",
            get(get_tool_compatibility_mode).put(set_tool_compatibility_mode),
        )
        .route(
            "/config/reported-input-tokens",
            get(get_reported_input_tokens).put(set_reported_input_tokens),
        )
        .route(
            "/config/account-throttle",
            get(get_account_throttle_config).put(set_account_throttle_config),
        )
        .route(
            "/config/model-api-retry",
            get(get_model_api_retry_config).put(set_model_api_retry_config),
        )
        .route(
            "/config/account-rpm-limit",
            get(get_account_rpm_limit_config).put(set_account_rpm_limit_config),
        )
        .route(
            "/config/quota-reset-recovery",
            get(get_quota_reset_recovery_config).put(set_quota_reset_recovery_config),
        )
        .route(
            "/config/self-heal",
            get(get_self_heal_config).put(set_self_heal_config),
        )
        .route(
            "/config/proxy-failover",
            get(get_proxy_failover_config).put(set_proxy_failover_config),
        )
        .route(
            "/config/log-governance",
            get(get_log_governance_config).put(set_log_governance_config),
        )
        .route(
            "/config/cache-metering",
            get(get_cache_metering_config).put(set_cache_metering_config),
        )
        .route(
            "/protocol-compatibility",
            get(get_protocol_compatibility).put(set_protocol_compatibility),
        )
        .route(
            "/config/session-affinity",
            get(get_session_affinity_config).put(set_session_affinity_config),
        )
        .route(
            "/config/credential-metadata-schema",
            get(get_credential_metadata_schema).put(set_credential_metadata_schema),
        )
        .route(
            "/config/global-proxy",
            get(get_global_proxy).put(set_global_proxy),
        )
        .route(
            "/config/custom-models",
            get(get_custom_models).put(set_custom_models),
        )
        .route(
            "/config/custom-headers",
            get(get_custom_headers).put(set_custom_headers),
        )
        .route(
            "/config/refusal-fallback",
            get(get_refusal_fallback_config).put(set_refusal_fallback_config),
        )
        .route(
            "/config/update",
            get(get_update_config).put(set_update_config),
        )
        .route("/config/admin-key", put(update_admin_key))
        .route("/system/update/pull", post(pull_update_image))
        .route("/system/update/apply", post(apply_image_update))
        .route("/system/update/rollback", post(rollback_image_update))
        .route("/system/update/check", get(check_update))
        .route("/system/update/rate-limit", post(check_rate_limit))
        .route("/auth/idc/start", post(start_idc_login))
        .route("/auth/idc/poll/{session_id}", post(poll_idc_login))
        .route("/auth/social/start", post(start_social_login))
        .route("/auth/social/poll/{session_id}", post(poll_social_login))
        .route(
            "/auth/social/complete/{session_id}",
            post(complete_social_login),
        )
        .route(
            "/credentials/{id}/relogin/social/start",
            post(start_social_relogin),
        )
        .route(
            "/credentials/{id}/relogin/social/poll/{session_id}",
            post(poll_social_relogin),
        )
        .route(
            "/credentials/{id}/relogin/social/complete/{session_id}",
            post(complete_social_relogin),
        )
        .route(
            "/credentials/{id}/relogin/idc/start",
            post(start_idc_relogin),
        )
        .route(
            "/credentials/{id}/relogin/idc/poll/{session_id}",
            post(poll_idc_relogin),
        )
        .route(
            "/client-keys",
            get(list_client_keys).post(create_client_key),
        )
        .route(
            "/client-keys/{id}",
            delete(delete_client_key).put(update_client_key),
        )
        .route("/client-keys/{id}/disabled", post(set_client_key_disabled))
        .route(
            "/client-keys/{id}/max-credits",
            post(set_client_key_max_credits),
        )
        .route(
            "/client-keys/{id}/reset-stats",
            post(reset_client_key_stats),
        )
        .route("/client-keys/{id}/rotate", post(rotate_client_key))
        .route("/groups", get(list_groups).post(create_group))
        .route("/groups/{name}", delete(delete_group).patch(update_group))
        .route("/stats/overview", get(stats_overview))
        .route("/stats/timeseries", get(stats_timeseries))
        .route("/stats/by-model", get(stats_by_model))
        .route("/stats/by-credential", get(stats_by_credential))
        .route("/stats/credential-activity", get(stats_credential_activity))
        .route("/stats/by-key", get(stats_by_key))
        .route("/traces/failure-stats", get(trace_failure_stats))
        .route("/traces/usage-source-stats", get(trace_usage_source_stats))
        .route("/traces", get(list_traces))
        .layer(middleware::from_fn_with_state(
            state.clone(),
            admin_auth_middleware,
        ));

    Router::new()
        .merge(authenticated)
        .layer(DefaultBodyLimit::max(MAX_ADMIN_BODY_SIZE))
        .with_state(state)
}

#[cfg(test)]
mod protocol_compatibility_tests {
    use std::sync::Arc;

    use axum::http::StatusCode;
    use serde_json::{Value, json};

    use super::*;
    use crate::admin::{AdminService, ClientKeyManager, GroupManager, TraceStore, UsageAggregator};
    use crate::kiro::token_manager::MultiTokenManager;
    use crate::model::config::{CodeExecutionMode, Config};

    struct FixtureFile(std::path::PathBuf);
    impl Drop for FixtureFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    #[tokio::test]
    async fn protocol_compatibility_api_persists_before_publishing_and_is_admin_only() {
        let file = FixtureFile(std::env::temp_dir().join(format!(
            "kiro-protocol-compatibility-{}.json",
            uuid::Uuid::new_v4()
        )));
        std::fs::write(&file.0, r#"{"region":"eu-central-1"}"#).unwrap();
        let manager = Arc::new(
            MultiTokenManager::new(Config::load(&file.0).unwrap(), Vec::new(), None, None, false)
                .unwrap(),
        );
        let runtime = manager.protocol_compatibility();
        let keys = Arc::new(ClientKeyManager::new());
        keys.create_with_key(
            "fixture".into(),
            None,
            None,
            "fixture-client-key".into(),
        );
        let state = AdminState::new(
            "fixture-admin-key",
            AdminService::new(manager, Vec::<String>::new()),
            keys,
            Arc::new(UsageAggregator::new()),
            Arc::new(TraceStore::open_in_memory().unwrap()),
            Arc::new(GroupManager::new()),
        );
        let app = create_admin_router(state);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!(
            "http://{}/protocol-compatibility",
            listener.local_addr().unwrap()
        );
        let task = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let client = reqwest::Client::builder()
            .no_proxy()
            .timeout(std::time::Duration::from_secs(5))
            .build()
            .unwrap();
        for key in [None, Some("fixture-client-key")] {
            let mut request = client.get(&url);
            if let Some(key) = key {
                request = request.header("x-api-key", key);
            }
            assert_eq!(request.send().await.unwrap().status(), StatusCode::UNAUTHORIZED);
        }
        let auth_get = || client.get(&url).header("x-api-key", "fixture-admin-key");
        let initial: Value = auth_get().send().await.unwrap().json().await.unwrap();
        assert_eq!(initial["codeExecutionMode"], "reject");
        assert_eq!(initial["searchIncrementalStreaming"], false);
        assert_eq!(initial["signatureMetadataCompat"], false);
        assert_eq!(initial["structuredIdentityCompat"], false);
        assert_eq!(initial["plainIdentityCompat"], false);
        assert_eq!(initial["naturalStyle"], false);
        assert_eq!(initial["searchContextCompat"], false);
        assert_eq!(initial["enabledKeyIds"], json!([]));
        assert_eq!(initial["diagnostics"]["codeExecutionBackend"], "unavailable");
        assert_eq!(initial["diagnostics"]["systemTransport"], "conversation_history");
        assert_eq!(initial["diagnostics"]["signatureReplay"], "unsupported");
        assert!(initial["diagnostics"]["moduleVersion"].is_string());
        let candidate = json!({
            "codeExecutionMode":"bridge",
            "searchIncrementalStreaming":true,
            "signatureMetadataCompat":true,
            "structuredIdentityCompat":true,
            "plainIdentityCompat":true,
            "naturalStyle":true,
            "searchContextCompat":true,
            "enabledKeyIds":[7,3,7]
        });
        let response = client
            .put(&url)
            .header("x-api-key", "fixture-admin-key")
            .json(&candidate)
            .send().await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let saved: Value = response.json().await.unwrap();
        assert_eq!(saved["enabledKeyIds"], json!([3,7]));
        assert!(saved["updatedAt"].is_string());
        assert_eq!(runtime.for_key(7).code_execution_mode, CodeExecutionMode::Bridge);
        assert!(runtime.for_key(3).search_incremental_streaming);
        assert!(!runtime.for_key(8).search_incremental_streaming);
        assert!(runtime.for_key(7).signature_metadata_compat);
        assert!(runtime.for_key(7).structured_identity_compat);
        assert!(runtime.for_key(7).plain_identity_compat);
        assert!(runtime.for_key(7).natural_style);
        assert!(runtime.for_key(7).search_context_compat);
        assert!(!runtime.for_key(8).signature_metadata_compat);
        assert!(!runtime.for_key(8).structured_identity_compat);
        assert!(!runtime.for_key(8).plain_identity_compat);
        assert!(!runtime.for_key(8).natural_style);
        assert!(!runtime.for_key(8).search_context_compat);
        let persisted = Config::load(&file.0).unwrap();
        assert_eq!(persisted.region, "eu-central-1");
        assert_eq!(persisted.protocol_compatibility.enabled_key_ids, vec![3,7]);
        let restarted = MultiTokenManager::new(persisted, Vec::new(), None, None, false).unwrap();
        assert_eq!(
            restarted.protocol_compatibility().for_key(7),
            runtime.for_key(7)
        );
        assert_eq!(
            client
                .put(&url)
                .header("x-api-key", "fixture-admin-key")
                .json(
                    &json!({"codeExecutionMode":"bridge","searchIncrementalStreaming":true,
                "signatureMetadataCompat":true,"enabledKeyIds":[]})
                )
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            auth_get()
                .send()
                .await
                .unwrap()
                .json::<Value>()
                .await
                .unwrap(),
            saved
        );
        for field in [
            "structuredIdentityCompat",
            "plainIdentityCompat",
            "naturalStyle",
            "searchContextCompat",
        ] {
            let mut unscoped = json!({"codeExecutionMode":"bridge","searchIncrementalStreaming":true,"enabledKeyIds":[]});
            unscoped[field] = json!(true);
            assert_eq!(
                client
                    .put(&url)
                    .header("x-api-key", "fixture-admin-key")
                    .json(&unscoped)
                    .send()
                    .await
                    .unwrap()
                    .status(),
                StatusCode::BAD_REQUEST
            );
        }
        for invalid in [
            json!({}),
            json!({"codeExecutionMode":"fake","searchIncrementalStreaming":true,"enabledKeyIds":[]}),
        ] {
            assert_eq!(
                client
                    .put(&url)
                    .header("x-api-key", "fixture-admin-key")
                    .json(&invalid)
                    .send()
                    .await
                    .unwrap()
                    .status(),
                StatusCode::UNPROCESSABLE_ENTITY
            );
        }
        std::fs::write(&file.0, "invalid json").unwrap();
        let response = client.put(&url).header("x-api-key", "fixture-admin-key")
            .json(&json!({"codeExecutionMode":"reject","searchIncrementalStreaming":false,"enabledKeyIds":[]}))
            .send().await.unwrap();
        assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(runtime.for_key(7).code_execution_mode, CodeExecutionMode::Bridge);
        let after_failure: Value = auth_get().send().await.unwrap().json().await.unwrap();
        assert_eq!(after_failure, saved);
        task.abort();
    }

    #[tokio::test]
    async fn protocol_compatibility_without_a_persistence_path_does_not_enable_features() {
        let manager = Arc::new(
            MultiTokenManager::new(Config::default(), Vec::new(), None, None, false).unwrap(),
        );
        let runtime = manager.protocol_compatibility();
        let service = AdminService::new(manager, Vec::<String>::new());
        let request = super::super::types::SetProtocolCompatibilityRequest {
            code_execution_mode: CodeExecutionMode::Bridge,
            search_incremental_streaming: true,
            signature_metadata_compat: false,
            structured_identity_compat: false,
            plain_identity_compat: false,
            natural_style: false,
            search_context_compat: false,
            enabled_key_ids: Vec::new(),
        };
        assert!(service.set_protocol_compatibility(request).is_err());
        assert_eq!(runtime.for_key(1).code_execution_mode, CodeExecutionMode::Reject);
        assert!(!runtime.for_key(1).search_incremental_streaming);
        assert!(runtime.snapshot().updated_at.is_none());
    }
}
