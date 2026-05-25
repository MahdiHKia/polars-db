use polars::prelude::*;
use serde_json::Value;

use crate::error::DbError;

// ── Phase 1: JSON expression-tree engine ─────────────────────────────────────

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

    group_by_collect(df, &by_exprs, agg_exprs)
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

// ── Phase 2: Native Polars Expr engine ───────────────────────────────────────

/// Execute a native Polars Expr query plan against a DataFrame.
///
/// Ops in the plan are the same as Phase 1 but filter/select/agg expressions are
/// serialised native Polars `Expr` JSON (from `expr.meta.serialize(format="json")`)
/// rather than the custom JSON tree.
///
/// ```json
/// {
///   "ops": [
///     { "type": "native_filter",      "expr": <polars Expr JSON> },
///     { "type": "native_select",      "exprs": [<expr>, …] },
///     { "type": "native_with_columns","exprs": [<expr>, …] },
///     { "type": "native_group_by",    "by": [<expr>, …], "agg": [<expr>, …] },
///     { "type": "native_sort",        "by": [<expr>, …], "descending": [bool, …] },
///     { "type": "native_limit",       "n": u32 }
///   ]
/// }
/// ```
pub fn execute_native(df: DataFrame, plan: &Value) -> Result<DataFrame, DbError> {
    let ops = plan["ops"]
        .as_array()
        .ok_or_else(|| DbError::InvalidMessage("plan missing 'ops' array".into()))?;

    let mut current = df;
    for op in ops {
        current = apply_native_op(current, op)?;
    }
    Ok(current)
}

fn apply_native_op(df: DataFrame, op: &Value) -> Result<DataFrame, DbError> {
    let op_type = op["type"]
        .as_str()
        .ok_or_else(|| DbError::InvalidMessage("op missing 'type' field".into()))?;

    match op_type {
        "native_filter" => native_filter(df, op),
        "native_select" => native_select(df, op),
        "native_with_columns" => native_with_columns(df, op),
        "native_group_by" => native_group_by(df, op),
        "native_sort" => native_sort(df, op),
        "native_limit" => native_limit(df, op),
        // Allow plain (Phase 1) ops to be mixed in native plans too
        "filter" => apply_filter(df, op),
        "select" => apply_select(df, op),
        "group_by" => apply_group_by(df, op),
        "sort" => apply_sort(df, op),
        "limit" => apply_limit(df, op),
        other => Err(DbError::UnknownOp(other.to_string())),
    }
}

fn parse_native_expr(val: &Value) -> Result<Expr, DbError> {
    let json_str = serde_json::to_string(val)?;
    serde_json::from_str::<Expr>(&json_str)
        .map_err(|e| DbError::InvalidMessage(format!("invalid Polars Expr JSON: {e}")))
}

fn parse_native_exprs(val: &Value) -> Result<Vec<Expr>, DbError> {
    val.as_array()
        .ok_or_else(|| DbError::InvalidMessage("expected array of Expr JSON".into()))?
        .iter()
        .map(parse_native_expr)
        .collect()
}

fn native_filter(df: DataFrame, op: &Value) -> Result<DataFrame, DbError> {
    let expr = parse_native_expr(&op["expr"])?;
    Ok(df.lazy().filter(expr).collect()?)
}

fn native_select(df: DataFrame, op: &Value) -> Result<DataFrame, DbError> {
    let exprs = parse_native_exprs(&op["exprs"])?;
    Ok(df.lazy().select(exprs).collect()?)
}

fn native_with_columns(df: DataFrame, op: &Value) -> Result<DataFrame, DbError> {
    let exprs = parse_native_exprs(&op["exprs"])?;
    Ok(df.lazy().with_columns(exprs).collect()?)
}

fn native_group_by(df: DataFrame, op: &Value) -> Result<DataFrame, DbError> {
    let by_exprs = parse_native_exprs(&op["by"])?;
    let agg_exprs = parse_native_exprs(&op["agg"])?;
    group_by_collect(df, &by_exprs, agg_exprs)
}

fn native_sort(df: DataFrame, op: &Value) -> Result<DataFrame, DbError> {
    let by_exprs = parse_native_exprs(&op["by"])?;
    let descending: Vec<bool> = op["descending"]
        .as_array()
        .ok_or_else(|| DbError::InvalidMessage("native_sort missing 'descending' array".into()))?
        .iter()
        .map(|v| v.as_bool().unwrap_or(false))
        .collect();
    let maintain_order = op["maintain_order"].as_bool().unwrap_or(false);

    Ok(df
        .lazy()
        .sort_by_exprs(
            by_exprs,
            SortMultipleOptions::default()
                .with_order_descending_multi(descending)
                .with_maintain_order(maintain_order),
        )
        .collect()?)
}

fn native_limit(df: DataFrame, op: &Value) -> Result<DataFrame, DbError> {
    let n = op["n"]
        .as_u64()
        .ok_or_else(|| DbError::InvalidMessage("native_limit missing 'n'".into()))?;
    Ok(df.lazy().limit(n as u32).collect()?)
}

// ── Shared group-by helper ────────────────────────────────────────────────────

/// Execute a group_by + agg and return the collected result.
///
/// ## Polars 0.53 workaround
///
/// Polars 0.53 routes "partitionable" group_by (≤ 2 simple keys + simple aggs
/// such as sum/min/max) through a streaming executor that requires the
/// `new_streaming` feature.  Without that feature the call panics at plan time.
///
/// Workaround: add two temporary columns containing `lit(0)` and include them
/// as extra group keys so the total key count reaches 3, which bypasses the
/// partitionable path.  The dummy columns are dropped from the result before
/// returning.
fn group_by_collect(
    df: DataFrame,
    by: &[Expr],
    agg: Vec<Expr>,
) -> Result<DataFrame, DbError> {
    const D1: &str = "__gb_dummy1__";
    const D2: &str = "__gb_dummy2__";

    let mut all_keys = by.to_vec();
    all_keys.push(col(D1));
    all_keys.push(col(D2));

    let result = df
        .lazy()
        .with_columns([lit(0i32).alias(D1), lit(0i32).alias(D2)])
        .group_by(all_keys)
        .agg(agg)
        .collect()?;

    Ok(result.drop_many([D1, D2]))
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

    // ── Phase 2 native Expr tests ─────────────────────────────────────────────

    #[test]
    fn test_native_filter() {
        let df = sample_df();
        // Python polars 1.41 format: col("age") > 30
        let plan = serde_json::json!({
            "ops": [{
                "type": "native_filter",
                "expr": {"BinaryExpr": {"left": {"Column": "age"}, "op": "Gt", "right": {"Literal": {"Dyn": {"Int": 30}}}}}
            }]
        });
        let result = execute_native(df, &plan).unwrap();
        let ages = result.column("age").unwrap().i32().unwrap();
        assert!(ages.into_iter().all(|v| v.unwrap() > 30));
    }

    #[test]
    fn test_native_select() {
        let df = sample_df();
        let plan = serde_json::json!({
            "ops": [{
                "type": "native_select",
                "exprs": [{"Column": "name"}, {"Column": "age"}]
            }]
        });
        let result = execute_native(df, &plan).unwrap();
        assert_eq!(result.width(), 2);
        assert!(result.column("name").is_ok());
    }

    #[test]
    fn test_native_with_columns() {
        let df = sample_df();
        // with_columns([col("age") * 2 aliased as "age2"])
        let plan = serde_json::json!({
            "ops": [{
                "type": "native_with_columns",
                "exprs": [{"Alias": [{"BinaryExpr": {"left": {"Column": "age"}, "op": "Multiply", "right": {"Literal": {"Dyn": {"Int": 2}}}}}, "age2"]}]
            }]
        });
        let result = execute_native(df, &plan).unwrap();
        assert!(result.column("age2").is_ok());
        let age = result.column("age").unwrap().i32().unwrap();
        let age2 = result.column("age2").unwrap().i32().unwrap();
        let age_v: Vec<i32> = age.into_iter().map(|v| v.unwrap()).collect();
        let age2_v: Vec<i32> = age2.into_iter().map(|v| v.unwrap()).collect();
        assert!(age_v.iter().zip(age2_v.iter()).all(|(a, b)| *b == *a * 2));
    }

    #[test]
    fn test_native_group_by() {
        let df = sample_df();
        // group_by(["country"]).agg([col("revenue").sum()])
        let plan = serde_json::json!({
            "ops": [{
                "type": "native_group_by",
                "by": [{"Column": "country"}],
                "agg": [{"Agg": {"Sum": {"Column": "revenue"}}}]
            }]
        });
        let result = execute_native(df, &plan).unwrap();
        assert_eq!(result.height(), 3);
        // Dummy columns must not appear in the result
        assert!(result.column("__gb_dummy1__").is_err());
        assert!(result.column("__gb_dummy2__").is_err());
    }

    #[test]
    fn test_native_sort() {
        let df = sample_df();
        let plan = serde_json::json!({
            "ops": [{
                "type": "native_sort",
                "by": [{"Column": "age"}],
                "descending": [true]
            }]
        });
        let result = execute_native(df, &plan).unwrap();
        let ages = result.column("age").unwrap().i32().unwrap();
        let vals: Vec<i32> = ages.into_iter().map(|v| v.unwrap()).collect();
        assert!(vals.windows(2).all(|w| w[0] >= w[1]));
    }

    #[test]
    fn test_native_chained() {
        let df = sample_df();
        let plan = serde_json::json!({
            "ops": [
                {
                    "type": "native_filter",
                    "expr": {"BinaryExpr": {"left": {"Column": "age"}, "op": "Gt", "right": {"Literal": {"Dyn": {"Int": 30}}}}}
                },
                {
                    "type": "native_group_by",
                    "by": [{"Column": "country"}],
                    "agg": [{"Agg": {"Sum": {"Column": "revenue"}}}]
                },
                {
                    "type": "native_sort",
                    "by": [{"Column": "revenue"}],
                    "descending": [true]
                },
                {
                    "type": "native_limit",
                    "n": 2
                }
            ]
        });
        let result = execute_native(df, &plan).unwrap();
        assert!(result.height() <= 2);
    }
}
