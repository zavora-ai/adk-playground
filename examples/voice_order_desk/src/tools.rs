//! The order system the agent can look things up in.

use adk_tool::{AdkError, tool};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Deserialize, JsonSchema)]
pub struct LookupOrderArgs {
    /// The order number, digits only
    pub order_number: String,
}

/// Look up the shipping status of an order by its order number.
#[tool]
pub async fn lookup_order(args: LookupOrderArgs) -> std::result::Result<Value, AdkError> {
    let digits: String = args
        .order_number
        .chars()
        .filter(char::is_ascii_digit)
        .collect();
    Ok(match digits.as_str() {
        "4712" => json!({
            "order_number": "4712", "status": "shipped", "carrier": "DHL",
            "shipped_on": "2026-11-27", "expected_delivery": "2026-12-01",
            "items": ["Rust in Action (book)", "USB-C dock"]
        }),
        "5521" => {
            json!({ "order_number": "5521", "status": "processing", "expected_ship": "2026-12-02" })
        }
        _ => json!({ "order_number": digits, "status": "not_found" }),
    })
}
