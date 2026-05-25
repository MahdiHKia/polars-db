use polars::prelude::*;
use serde_json::Value;

use crate::error::DbError;

/// Execute a JSON query plan against a DataFrame.
///
/// The plan has the shape:
/// ```json
/// { "ops": [ { "type": "filter", ... }, { "type": "select", ... }, ... ] }
/// ```
pub fn execute(df: DataFrame, plan: &Value) -> Result<DataFrame, DbError> {
    let ops = plan["ops"]
        .as_array()
        .ok_or_else(|| DbError::InvalidMessage("plan missing 'ops' array".into()))?;

    let mut current = df;
    for op in ops {
        current = apply_op(current, op)?;
    }
    Ok(current)
}

fn apply_op(df: DataFrame, op: &Value) -> Result<DataFrame, DbError> {
    let op_type = op["type"]
        .as_str()
        .ok_or_else(|| DbError::InvalidMessage("op missing 'type' field".into()))?;

    match op_type {
        "filter" => apply_filter(df, op),
        "select" => apply_select(df, op),
        "group_by" => apply_group_by(df, op),
        "sort" => apply_sort(df, op),
        "limit" => apply_limit(df, op),
        other => Err(DbError::UnknownOp(other.to_string())),
    }
}

// ── filter ────────────────────────────────────────────────────────────────────

fn apply_filter(df: DataFrame, op: &Value) -> Result<DataFrame, DbError> {
    let expr_val = &op["expr"];
    let predicate = build_filter_expr(expr_val)?;
    Ok(df.lazy().filter(predicate).collect()?)
}

fn build_filter_expr(expr: &Value) -> Result<Expr, DbError> {
    let col_name = expr["col"]
        .as_str()
        .ok_or_else(|| DbError::InvalidMessage("filter expr missing 'col'".into()))?;
    let op_str = expr["op"]
        .as_str()
        .ok_or_else(|| DbError::InvalidMessage("filter expr missing 'op'".into()))?;
    let val = &expr["val"];

    let lhs = col(col_name);
    let rhs = json_val_to_lit(val)?;

    let predicate = match op_str {
        ">" => lhs.gt(rhs),
        "<" => lhs.lt(rhs),
        "==" => lhs.eq(rhs),
        ">=" => lhs.gt_eq(rhs),
        "<=" => lhs.lt_eq(rhs),
        "!=" => lhs.neq(rhs),
        other => {
            return Err(DbError::InvalidMessage(format!(
                "unknown filter op: {other}"
            )))
        }
    };
    Ok(predicate)
}

fn json_val_to_lit(val: &Value) -> Result<Expr, DbError> {
    match val {
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Ok(lit(i))
            } else if let Some(f) = n.as_f64() {
                Ok(lit(f))
            } else {
                Err(DbError::InvalidMessage("unrepresentable number".into()))
            }
        }
        Value::String(s) => Ok(lit(s.as_str())),
        Value::Bool(b) => Ok(lit(*b)),
        other => Err(DbError::InvalidMessage(format!(
            "unsupported literal type: {other}"
        ))),
    }
}

// ── select ────────────────────────────────────────────────────────────────────

fn apply_select(df: DataFrame, op: &Value) -> Result<DataFrame, DbError> {
    let cols_val = op["cols"]
        .as_array()
        .ok_or_else(|| DbError::InvalidMessage("select op missing 'cols'".into()))?;

    let exprs: Vec<Expr> = cols_val
        .iter()
        .map(|v| {
            v.as_str()
                .map(col)
                .ok_or_else(|| DbError::InvalidMessage("select cols must be strings".into()))
        })
        .collect::<Result<_, _>>()?;

    Ok(df.lazy().select(exprs).collect()?)
}

// ── group_by ──────────────────────────────────────────────────────────────────

fn apply_group_by(df: DataFrame, op: &Value) -> Result<DataFrame, DbError> {
    let by_val = op["by"]
        .as_array()
        .ok_or_else(|| DbError::InvalidMessage("group_by op missing 'by'".into()))?;

    let by_exprs: Vec<Expr> = by_val
        .iter()
        .map(|v| {
            v.as_str()
                .map(col)
                .ok_or_else(|| DbError::InvalidMessage("group_by 'by' must be strings".into()))
        })
        .collect::<Result<_, _>>()?;

    let agg_val = op["agg"]
        .as_array()
        .ok_or_else(|| DbError::InvalidMessage("group_by op missing 'agg'".into()))?;

    let agg_exprs: Vec<Expr> = agg_val
        .iter()
        .map(build_agg_expr)
        .collect::<Result<_, _>>()?;

    Ok(df.lazy().group_by(by_exprs).agg(agg_exprs).collect()?)
}

fn build_agg_expr(spec: &Value) -> Result<Expr, DbError> {
    let col_name = spec["col"]
        .as_str()
        .ok_or_else(|| DbError::InvalidMessage("agg spec missing 'col'".into()))?;
    let func = spec["fn"]
        .as_str()
        .ok_or_else(|| DbError::InvalidMessage("agg spec missing 'fn'".into()))?;

    let base = col(col_name);
    let expr = match func {
        "sum" => base.sum(),
        "mean" => base.mean(),
        "min" => base.min(),
        "max" => base.max(),
        "count" => base.count(),
        other => {
            return Err(DbError::InvalidMessage(format!(
                "unknown agg fn: {other}"
            )))
        }
    };
    Ok(expr)
}

// ── sort ──────────────────────────────────────────────────────────────────────

fn apply_sort(df: DataFrame, op: &Value) -> Result<DataFrame, DbError> {
    let by = op["by"]
        .as_str()
        .ok_or_else(|| DbError::InvalidMessage("sort op missing 'by'".into()))?;
    let desc = op["desc"].as_bool().unwrap_or(false);

    Ok(df
        .lazy()
        .sort(
            [by],
            SortMultipleOptions::default().with_order_descending(desc),
        )
        .collect()?)
}

// ── limit ─────────────────────────────────────────────────────────────────────

fn apply_limit(df: DataFrame, op: &Value) -> Result<DataFrame, DbError> {
    let n = op["n"]
        .as_u64()
        .ok_or_else(|| DbError::InvalidMessage("limit op missing 'n'".into()))?;
    Ok(df.lazy().limit(n as u32).collect()?)
}

// ── tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use polars::prelude::{df, DataFrame};

    fn sample_df() -> DataFrame {
        let n = 100i32;
        df! {
            "name"    => (0..n).map(|i| format!("person_{i}")).collect::<Vec<_>>(),
            "age"     => (0..n).map(|i| 20 + (i % 60)).collect::<Vec<_>>(),
            "country" => (0..n).map(|i| if i % 3 == 0 { "DE" } else if i % 3 == 1 { "US" } else { "FR" }).collect::<Vec<_>>(),
            "revenue" => (0..n).map(|i| f64::from(i) * 10.0).collect::<Vec<_>>(),
        }
        .unwrap()
    }

    #[test]
    fn test_filter_gt() {
        let df = sample_df();
        let plan = serde_json::json!({
            "ops": [{ "type": "filter", "expr": { "col": "age", "op": ">", "val": 50 } }]
        });
        let result = execute(df, &plan).unwrap();
        let ages = result.column("age").unwrap().i32().unwrap();
        assert!(ages.into_iter().all(|v| v.unwrap() > 50));
    }

    #[test]
    fn test_select() {
        let df = sample_df();
        let plan = serde_json::json!({
            "ops": [{ "type": "select", "cols": ["name", "age"] }]
        });
        let result = execute(df, &plan).unwrap();
        assert_eq!(result.width(), 2);
        assert!(result.column("name").is_ok());
        assert!(result.column("age").is_ok());
    }

    #[test]
    fn test_group_by_sum() {
        let df = sample_df();
        let plan = serde_json::json!({
            "ops": [{
                "type": "group_by",
                "by": ["country"],
                "agg": [{ "col": "revenue", "fn": "sum" }]
            }]
        });
        let result = execute(df, &plan).unwrap();
        // Should have 3 countries
        assert_eq!(result.height(), 3);
    }

    #[test]
    fn test_sort_desc() {
        let df = sample_df();
        let plan = serde_json::json!({
            "ops": [{ "type": "sort", "by": "age", "desc": true }]
        });
        let result = execute(df, &plan).unwrap();
        let ages = result.column("age").unwrap().i32().unwrap();
        let vals: Vec<i32> = ages.into_iter().map(|v| v.unwrap()).collect();
        assert!(vals.windows(2).all(|w| w[0] >= w[1]));
    }

    #[test]
    fn test_limit() {
        let df = sample_df();
        let plan = serde_json::json!({
            "ops": [{ "type": "limit", "n": 10 }]
        });
        let result = execute(df, &plan).unwrap();
        assert_eq!(result.height(), 10);
    }

    #[test]
    fn test_chained_ops() {
        let df = sample_df();
        let plan = serde_json::json!({
            "ops": [
                { "type": "filter",   "expr": { "col": "age", "op": ">", "val": 30 } },
                { "type": "group_by", "by": ["country"], "agg": [{ "col": "revenue", "fn": "sum" }] },
                { "type": "sort",     "by": "revenue", "desc": true },
                { "type": "limit",    "n": 3 }
            ]
        });
        let result = execute(df, &plan).unwrap();
        assert!(result.height() <= 3);
    }
}
