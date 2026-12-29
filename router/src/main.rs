//! The part of our router that agentgateway doesn't have: it scans each request for secrets, and keeps agentgateway's
//! settings and keys true.

mod config;
mod fault;
mod plan;
mod rules;
mod scan;
mod serve;
mod settings;
mod upkeep;

use config::Config;
use envoy_types::pb::envoy::service::ext_proc::v3::external_processor_server::ExternalProcessorServer;
use fault::{Fault, Result, Told};
use kingfisher_rules::{RuleCacheConfig, RulesDatabase};
use std::{
    path::{Path, PathBuf},
    time::Instant,
};
use tonic::transport::server::TcpIncoming;

const LARGEST_REQUEST: usize = 64 << 20;

#[tokio::main]
async fn main() -> Result<()> {
    let path = PathBuf::from(std::env::args().nth(1).told("usage: krepis-router <config.toml>")?);
    let text = std::fs::read_to_string(&path).told("the config")?;
    let mut config: Config = toml::from_str(&text).told("the config")?;
    let folder = path.parent().unwrap_or(Path::new(""));
    config.models = folder.join(config.models);
    let address = config.scan;
    let (alive, upkeep_ended) = tokio::sync::oneshot::channel::<()>();
    std::thread::spawn(move || {
        let _alive = alive;
        upkeep::Upkeep::new(config).run();
    });
    let start = Instant::now();
    // The compiled rules are kept in KF_RULE_CACHE_DIR, because compiling them takes about 15 seconds.
    let rules = RulesDatabase::from_rule_collection_with_cache(rules::all()?, &RuleCacheConfig::from_dir_or_env(None))
        .map_err(|_| Fault::new("the rules don't compile"))?;
    let count = rules.num_rules();
    let service = serve::Service::new(scan::Scan::new(rules));
    // Only now, so that a request before this is refused.
    let incoming = TcpIncoming::bind(address)
        .told("the address of the scan")?
        .with_nodelay(Some(true));
    serve::log(
        "ready",
        serde_json::json!({"rules": count, "seconds": start.elapsed().as_secs_f64()}),
    );
    let served = tonic::transport::Server::builder()
        .add_service(
            ExternalProcessorServer::new(service)
                .max_decoding_message_size(LARGEST_REQUEST)
                .max_encoding_message_size(LARGEST_REQUEST),
        )
        .serve_with_incoming(incoming);
    tokio::select! {
        ended = served => ended.told("the scan's server"),
        // Only a panic ends it. The program ends too, so that whatever started it sees that and starts it again.
        _ = upkeep_ended => Err(Fault::new("the upkeep ended")),
    }
}
