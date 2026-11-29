pub(crate) const DONE: &str = "[DONE]";

#[derive(Default)]
pub(crate) struct SseParser {
    line: Vec<u8>,
    data: String,
    has_data: bool,
}

impl SseParser {
    pub(crate) fn push(&mut self, chunk: &[u8]) -> Vec<String> {
        let mut events = Vec::new();
        let mut rest = chunk;
        while let Some(newline) = rest.iter().position(|b| *b == b'\n') {
            self.line.extend_from_slice(&rest[..newline]);
            rest = &rest[newline + 1..];
            events.extend(self.end_line());
        }
        self.line.extend_from_slice(rest);
        events
    }

    pub(crate) fn finish(&mut self) -> Option<String> {
        let completed = if self.line.is_empty() {
            None
        } else {
            self.end_line()
        };
        completed.or_else(|| self.dispatch())
    }

    fn end_line(&mut self) -> Option<String> {
        if self.line.last() == Some(&b'\r') {
            self.line.pop();
        }
        let event = if self.line.is_empty() {
            self.dispatch()
        } else {
            if let Some(value) = self.line.strip_prefix(b"data:") {
                let value = value.strip_prefix(b" ").unwrap_or(value);
                if self.has_data {
                    self.data.push('\n');
                }
                self.data.push_str(&String::from_utf8_lossy(value));
                self.has_data = true;
            }
            None
        };
        self.line.clear();
        event
    }

    fn dispatch(&mut self) -> Option<String> {
        if !self.has_data {
            return None;
        }
        self.has_data = false;
        Some(std::mem::take(&mut self.data))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_events_split_across_arbitrary_chunk_boundaries() {
        let body = b": OPENROUTER PROCESSING\n\ndata: {\"a\":1}\n\ndata: {\"b\":2}\r\n\r\ndata: [DONE]\n\n";
        for cut in 0..body.len() {
            let mut parser = SseParser::default();
            let mut events = parser.push(&body[..cut]);
            events.extend(parser.push(&body[cut..]));
            assert_eq!(
                events,
                vec!["{\"a\":1}", "{\"b\":2}", DONE],
                "chunk boundary at {cut}"
            );
            assert_eq!(parser.finish(), None);
        }
    }

    #[test]
    fn parses_edge_case_framing_and_flushes_the_tail_on_finish() {
        let cases = [
            (
                "comments and other fields are ignored, multiline data is joined",
                "event: chunk\nid: 7\n: keepalive\ndata: first\ndata:second\n\n",
                vec!["first\nsecond"],
                None,
            ),
            (
                "an empty data line still makes an event",
                "data:\n\ndata: x\n\n",
                vec!["", "x"],
                None,
            ),
            ("no trailing newline", "data: tail", vec![], Some("tail")),
            ("no blank line", "data: line\n", vec![], Some("line")),
            (
                "trailing comment",
                "data: kept\n: trailing comment",
                vec![],
                Some("kept"),
            ),
            (
                "crlf blank line cut after the cr",
                "data: x\r\n\r",
                vec![],
                Some("x"),
            ),
        ];
        for (case, input, events, tail) in cases {
            let mut parser = SseParser::default();
            assert_eq!(parser.push(input.as_bytes()), events, "{case}");
            assert_eq!(parser.finish().as_deref(), tail, "{case}");
            assert_eq!(parser.finish(), None, "{case}: flushing twice");
        }
    }
}
