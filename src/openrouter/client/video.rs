use anyhow::{Context, Result};
use reqwest::Method;

use crate::openrouter::{
    OpenRouterClient, VideoPollResponse, VideoSubmitBody, VideoSubmitResponse, content_type,
    path_segment,
};

impl OpenRouterClient {
    pub async fn submit_video(&self, req: &VideoSubmitBody) -> Result<VideoSubmitResponse> {
        let rb = self.request(Method::POST, "/videos").json(req);
        let (body, _generation_id) = self.send_json_receipted(rb, "/videos").await?;
        Ok(body)
    }

    pub async fn poll_video(&self, job_id: &str) -> Result<VideoPollResponse> {
        let path = format!("/videos/{}", path_segment(job_id));
        let rb = self.request(Method::GET, &path);
        self.send_json(rb, &path).await
    }

    pub async fn download_video(&self, job_id: &str, index: usize) -> Result<(String, Vec<u8>)> {
        let path = format!("/videos/{}/content", path_segment(job_id));
        let rb = self
            .request(Method::GET, &path)
            .query(&[("index", index.to_string())]);
        let resp = self.send_checked(rb, &path).await?;
        let content_type = content_type(&resp, "video/mp4");
        let bytes = resp
            .bytes()
            .await
            .context("failed to read video content bytes")?;
        Ok((content_type, bytes))
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;
    use wiremock::matchers::{body_partial_json, method, path, query_param};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use crate::openrouter::{OpenRouterClient, VideoSubmitBody};

    fn body(model: &str, prompt: &str) -> VideoSubmitBody {
        VideoSubmitBody {
            model: model.to_string(),
            prompt: Some(prompt.to_string()),
            duration: None,
            resolution: None,
            aspect_ratio: None,
            size: None,
            frame_images: vec![],
            input_references: vec![],
            generate_audio: None,
            seed: None,
            creativity: None,
            upscale_factor: None,
            provider: None,
        }
    }

    #[tokio::test]
    async fn submit_video_posts_body_and_surfaces_error_body() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/videos"))
            .and(body_partial_json(
                json!({ "model": "google/veo-3.1", "prompt": "a dog", "duration": 4 }),
            ))
            .respond_with(ResponseTemplate::new(202).set_body_json(json!({
                "id": "vid-1",
                "polling_url": "https://openrouter.ai/api/v1/videos/vid-1",
                "status": "pending"
            })))
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/videos"))
            .and(body_partial_json(json!({ "model": "m" })))
            .respond_with(ResponseTemplate::new(400).set_body_string("{\"error\":\"unsupported\"}"))
            .mount(&server)
            .await;

        let client = OpenRouterClient::with_base_url(server.uri(), "test-key");
        let ok = VideoSubmitBody {
            duration: Some(4),
            aspect_ratio: Some("16:9".to_string()),
            generate_audio: Some(false),
            ..body("google/veo-3.1", "a dog")
        };
        assert_eq!(client.submit_video(&ok).await.unwrap().id, "vid-1");
        let err = client.submit_video(&body("m", "p")).await.unwrap_err();
        assert!(err.to_string().contains("unsupported"));
    }

    #[tokio::test]
    async fn poll_video_parses_status_urls_and_usage_and_escapes_job_id() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/videos/vid-1"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "vid-1",
                "generation_id": "gen-7",
                "status": "completed",
                "unsigned_urls": ["https://cdn/0.mp4", "https://cdn/1.mp4"],
                "usage": { "cost": 0.9, "is_byok": false }
            })))
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/videos/..%2Fkey"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"status": "pending"})))
            .expect(1)
            .mount(&server)
            .await;

        let client = OpenRouterClient::with_base_url(server.uri(), "test-key");
        let poll = client.poll_video("vid-1").await.unwrap();
        assert_eq!(poll.status, crate::openrouter::VideoStatus::Completed);
        assert_eq!(poll.generation_id.as_deref(), Some("gen-7"));
        assert_eq!(poll.unsigned_urls.len(), 2);
        assert_eq!(poll.usage.unwrap().cost, Some(0.9));
        client.poll_video("../key").await.unwrap();
    }

    #[tokio::test]
    async fn download_video_returns_content_type_and_bytes() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/videos/vid-1/content"))
            .and(query_param("index", "2"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "video/webm; charset=binary")
                    .set_body_bytes(b"WEBM".to_vec()),
            )
            .mount(&server)
            .await;

        let client = OpenRouterClient::with_base_url(server.uri(), "test-key");
        let (mime, bytes) = client.download_video("vid-1", 2).await.unwrap();
        assert_eq!(mime, "video/webm");
        assert_eq!(bytes, b"WEBM");
    }
}
