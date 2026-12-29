//! The secret scan of our router: agentgateway asks it about each request before a provider gets it.

mod fault;
mod rules;
mod scan;
mod serve;
mod walk;

use envoy_types::pb::envoy::service::ext_proc::v3::external_processor_server::ExternalProcessorServer;
use fault::{Fault, Result, Told};
use kingfisher_rules::{RuleCacheConfig, RulesDatabase};
use std::{net::SocketAddr, time::Instant};
use tonic::transport::server::TcpIncoming;

const LARGEST_REQUEST: usize = 64 << 20;

#[tokio::main]
async fn main() -> Result<()> {
    let address = std::env::args().nth(1).told("usage: krepis-router <address:port>")?;
    let address: SocketAddr = address.parse().told("the address")?;
    // Before the rules are ready, so that a request waits for them and a second program on this address ends at once.
    let incoming = TcpIncoming::bind(address).told("the address")?.with_nodelay(Some(true));
    let start = Instant::now();
    // The compiled rules are kept in KF_RULE_CACHE_DIR, because compiling them takes about 15 seconds.
    let rules = RulesDatabase::from_rule_collection_with_cache(rules::all()?, &RuleCacheConfig::from_dir_or_env(None))
        .map_err(|_| Fault::new("the rules don't compile"))?;
    let count = rules.num_rules();
    let service = serve::Service::new(scan::Scan::new(rules));
    serve::log(
        "ready",
        serde_json::json!({"rules": count, "seconds": start.elapsed().as_secs_f64()}),
    );
    tonic::transport::Server::builder()
        .add_service(
            ExternalProcessorServer::new(service)
                .max_decoding_message_size(LARGEST_REQUEST)
                .max_encoding_message_size(LARGEST_REQUEST),
        )
        .serve_with_incoming(incoming)
        .await
        .told("the server")
}
