CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS images (
  id          BIGSERIAL PRIMARY KEY,
  photo_uuid  TEXT NOT NULL UNIQUE,
  embedding   VECTOR(512) NOT NULL,   -- must match the embedding model's output size
  model       TEXT NOT NULL,
  source      TEXT NOT NULL CHECK (source IN ('original', 'derivative')),
  taken_at    TIMESTAMPTZ,
  created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS images_embedding_hnsw
  ON images USING hnsw (embedding vector_cosine_ops);
