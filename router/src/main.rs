//! The secret scan of our router: agentgateway asks it about each request before a provider gets it.

mod fault;
mod room;
mod rules;
mod scan;
mod serve;

use envoy_types::pb::envoy::service::ext_proc::v3::external_processor_server::ExternalProcessorServer;
use fault::{Fault, Result, Told};
use kingfisher_rules::{RuleCacheConfig, RulesDatabase};
use std::{net::SocketAddr, sync::Arc, time::Instant};
use tonic::transport::server::TcpIncoming;

#[tokio::main]
async fn main() -> Result<()> {
    let address = std::env::args().nth(1).told("usage: krepis-router <address:port>")?;
    let address: SocketAddr = address.parse().told("the address")?;
    // The words of a panic can quote a request, so only its place is told.
    std::panic::set_hook(Box::new(|panic| {
        serve::end(&panic.location().map(ToString::to_string).unwrap_or_default());
    }));
    let start = Instant::now();
    // The compiled rules are kept in KF_RULE_CACHE_DIR, because compiling them takes about 15 seconds.
    let rules = RulesDatabase::from_rule_collection_with_cache(rules::all()?, &RuleCacheConfig::from_dir_or_env(None))
        .map_err(|_| Fault::new("the rules don't compile"))?;
    let count = rules.num_rules();
    let room = room::Room::open(Arc::new(scan::Scan::new(rules))).await;
    // Only now, so that an open port means that it scans.
    let incoming = TcpIncoming::bind(address).told("the address")?.with_nodelay(Some(true));
    serve::log(
        "ready",
        serde_json::json!({"rules": count, "seconds": start.elapsed().as_secs_f64()}),
    );
    tonic::transport::Server::builder()
        .add_service(
            ExternalProcessorServer::new(serve::Service::new(room))
                .max_decoding_message_size(room::LARGEST_REQUEST)
                .max_encoding_message_size(room::LARGEST_REQUEST),
        )
        .serve_with_incoming(incoming)
        .await
        .told("the server")
}
