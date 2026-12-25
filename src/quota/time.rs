//! Pure-Rust ISO-8601 UTC timestamp, Google protobuf duration, and rate-limit reset header
//! parsers using checked and saturating arithmetic (`CS-36`).

const MILLIS_PER_SEC: u64 = 1_000;
const SECS_PER_MINUTE: i64 = 60;
const SECS_PER_HOUR: i64 = 3_600;
const SECS_PER_DAY: i64 = 86_400;

/// Parse an ISO-8601 / RFC 3339 UTC timestamp (`YYYY-MM-DDTHH:MM:SS[.fff...]Z` or `+00:00`) into
/// Unix epoch milliseconds using checked Gregorian calendar arithmetic (`CS-36`).
pub fn parse_iso8601_utc_unix_ms(raw: &str) -> Option<u64> {
    let trimmed = raw.trim();
    if trimmed.len() < 20 || !trimmed.is_ascii() {
        return None;
    }
    let body = trimmed
        .strip_suffix('Z')
        .or_else(|| trimmed.strip_suffix('z'))
        .or_else(|| trimmed.strip_suffix("+00:00"))
        .or_else(|| trimmed.strip_suffix("-00:00"))?;

    let bytes = body.as_bytes();
    if bytes.len() < 19
        || bytes.get(4) != Some(&b'-')
        || bytes.get(7) != Some(&b'-')
        || !matches!(bytes.get(10), Some(b'T' | b't' | b' '))
        || bytes.get(13) != Some(&b':')
        || bytes.get(16) != Some(&b':')
    {
        return None;
    }

    let year = parse_ascii_u32(body.get(0..4)?)?;
    let month = parse_ascii_u32(body.get(5..7)?)?;
    let day = parse_ascii_u32(body.get(8..10)?)?;
    let hour = parse_ascii_u32(body.get(11..13)?)?;
    let minute = parse_ascii_u32(body.get(14..16)?)?;
    let second = parse_ascii_u32(body.get(17..19)?)?;

    if year < 1970 || hour > 23 || minute > 59 || second > 59 {
        return None;
    }
    let max_day = days_in_month(year, month)?;
    if day == 0 || day > max_day {
        return None;
    }

    let frac_ms = if body.len() > 19 {
        let after_dot = body.get(19..)?.strip_prefix('.')?;
        if after_dot.is_empty() || !after_dot.bytes().all(|byte| byte.is_ascii_digit()) {
            return None;
        }
        parse_fractional_millis(after_dot)
    } else {
        0
    };

    let days_since_epoch = days_from_civil(year, month, day)?;
    if days_since_epoch < 0 {
        return None;
    }
    let total_secs = days_since_epoch
        .checked_mul(SECS_PER_DAY)?
        .checked_add(i64::from(hour).checked_mul(SECS_PER_HOUR)?)?
        .checked_add(i64::from(minute).checked_mul(SECS_PER_MINUTE)?)?
        .checked_add(i64::from(second))?;
    let secs_u64 = u64::try_from(total_secs).ok()?;
    secs_u64.checked_mul(MILLIS_PER_SEC)?.checked_add(frac_ms)
}

/// Parse a Go / Google protobuf duration string (`"42s"`, `"1.5s"`, `"500ms"`, `"1m30s"`,
/// `"2h15m10s"`) into milliseconds using saturating arithmetic (`CS-36`).
pub fn parse_google_duration_ms(raw: &str) -> Option<u64> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || !trimmed.is_ascii() || trimmed.starts_with('-') {
        return None;
    }

    // Bare integer or decimal seconds (e.g. `"30"`, `"1.5"`).
    if trimmed
        .bytes()
        .all(|byte| byte.is_ascii_digit() || byte == b'.')
    {
        return parse_scaled_decimal_ms(trimmed, MILLIS_PER_SEC);
    }

    let mut total_ms: u64 = 0;
    let mut cursor = 0;
    let mut parsed_any = false;
    let bytes = trimmed.as_bytes();

    while cursor < bytes.len() {
        let num_start = cursor;
        while bytes
            .get(cursor)
            .is_some_and(|byte| byte.is_ascii_digit() || *byte == b'.')
        {
            cursor = cursor.saturating_add(1);
        }
        if cursor == num_start {
            return None;
        }
        let num_str = trimmed.get(num_start..cursor)?;

        let unit_start = cursor;
        while bytes.get(cursor).is_some_and(u8::is_ascii_alphabetic) {
            cursor = cursor.saturating_add(1);
        }
        let unit = trimmed.get(unit_start..cursor)?;
        let segment_ms = match unit {
            "ms" => parse_scaled_decimal_ms(num_str, 1)?,
            "s" => parse_scaled_decimal_ms(num_str, MILLIS_PER_SEC)?,
            "m" => parse_scaled_decimal_ms(num_str, 60_000)?,
            "h" => parse_scaled_decimal_ms(num_str, 3_600_000)?,
            "d" => parse_scaled_decimal_ms(num_str, 86_400_000)?,
            _ => return None,
        };
        total_ms = total_ms.saturating_add(segment_ms);
        parsed_any = true;
    }

    parsed_any.then_some(total_ms)
}

/// Parse a rate-limit reset header value (ISO-8601 UTC timestamp, Unix seconds/milliseconds,
/// or duration string relative to `now_unix_ms`) into Unix epoch milliseconds.
pub(super) fn parse_reset_timestamp_ms(raw: &str, now_unix_ms: u64) -> Option<u64> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some(iso_ms) = parse_iso8601_utc_unix_ms(trimmed) {
        return Some(iso_ms);
    }
    // Unix epoch timestamps (seconds >= 10^9 or milliseconds >= 10^12).
    if trimmed.bytes().all(|byte| byte.is_ascii_digit()) {
        let numeric = trimmed.parse::<u64>().ok()?;
        if numeric >= 1_000_000_000_000 {
            return Some(numeric);
        }
        if numeric >= 1_000_000_000 {
            return Some(numeric.saturating_mul(MILLIS_PER_SEC));
        }
        return Some(now_unix_ms.saturating_add(numeric.saturating_mul(MILLIS_PER_SEC)));
    }
    parse_google_duration_ms(trimmed).map(|delta| now_unix_ms.saturating_add(delta))
}

fn parse_scaled_decimal_ms(num_str: &str, unit_ms: u64) -> Option<u64> {
    if num_str.is_empty() {
        return None;
    }
    if let Some((whole_str, frac_str)) = num_str.split_once('.') {
        if whole_str.is_empty()
            || frac_str.is_empty()
            || !whole_str.bytes().all(|byte| byte.is_ascii_digit())
            || !frac_str.bytes().all(|byte| byte.is_ascii_digit())
        {
            return None;
        }
        let whole = whole_str.parse::<u64>().unwrap_or(u64::MAX);
        let frac_thousandths = parse_fractional_millis(frac_str);
        let whole_part = whole.saturating_mul(unit_ms);
        let frac_part = u128::from(frac_thousandths)
            .saturating_mul(u128::from(unit_ms))
            .checked_div(1_000)
            .unwrap_or(0);
        let frac_u64 = u64::try_from(frac_part).unwrap_or(u64::MAX);
        Some(whole_part.saturating_add(frac_u64))
    } else {
        if !num_str.bytes().all(|byte| byte.is_ascii_digit()) {
            return None;
        }
        let whole = num_str.parse::<u64>().unwrap_or(u64::MAX);
        Some(whole.saturating_mul(unit_ms))
    }
}

fn parse_fractional_millis(frac_digits: &str) -> u64 {
    let mut millis: u64 = 0;
    let mut places: u32 = 0;
    for byte in frac_digits.bytes() {
        if places < 3 {
            let digit = u64::from(byte.saturating_sub(b'0'));
            millis = millis.saturating_mul(10).saturating_add(digit);
            places = places.saturating_add(1);
        } else {
            break;
        }
    }
    while places < 3 {
        millis = millis.saturating_mul(10);
        places = places.saturating_add(1);
    }
    millis
}

fn parse_ascii_u32(segment: &str) -> Option<u32> {
    if segment.is_empty() || !segment.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    segment.parse::<u32>().ok()
}

const fn is_leap_year(year: u32) -> bool {
    (year.is_multiple_of(4) && !year.is_multiple_of(100)) || year.is_multiple_of(400)
}

const fn days_in_month(year: u32, month: u32) -> Option<u32> {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => Some(31),
        4 | 6 | 9 | 11 => Some(30),
        2 => Some(if is_leap_year(year) { 29 } else { 28 }),
        _ => None,
    }
}

/// Howard Hinnant's Gregorian calendar civil-date to Unix days conversion using checked math.
fn days_from_civil(year: u32, month: u32, day: u32) -> Option<i64> {
    let adjusted_year = i64::from(year).checked_sub(i64::from(month <= 2))?;
    let era = adjusted_year.div_euclid(400);
    let year_of_era = adjusted_year.rem_euclid(400);
    let shifted_month = if month > 2 {
        i64::from(month).checked_sub(3)?
    } else {
        i64::from(month).checked_add(9)?
    };
    let day_of_year = shifted_month
        .checked_mul(153)?
        .checked_add(2)?
        .checked_div(5)?
        .checked_add(i64::from(day))?
        .checked_sub(1)?;
    let day_of_era = year_of_era
        .checked_mul(365)?
        .checked_add(year_of_era / 4)?
        .checked_sub(year_of_era / 100)?
        .checked_add(day_of_year)?;
    era.checked_mul(146_097)?
        .checked_add(day_of_era)?
        .checked_sub(719_468)
}
