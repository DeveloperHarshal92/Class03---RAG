import { PDFParse } from "pdf-parse";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import { MistralAIEmbeddings } from "@langchain/mistralai";
import dotenv from "dotenv/config";
import { Pinecone } from "@pinecone-database/pinecone";
import fs from "fs";
import { text } from "stream/consumers";

// Pinecone rag setup
const pc = new Pinecone({ apiKey: process.env.PINECONE_API_KEY });
const index = pc.index("cohort-2-rag");

// 1.Read pdf
// let dataBuffer = fs.readFileSync("story.pdf");

// const parser = new PDFParse({
//   data: dataBuffer,
// });

// const data = await parser.getText();

const embeddings = new MistralAIEmbeddings({
  apiKey: process.env.MISTRAL_API_KEY,
  model: "mistral-embed",
});

// 2.Split text into chunks
// const splitter = new RecursiveCharacterTextSplitter({
//   chunkSize: 500,
//   chunkOverlap: 0,
// });

// const chunks = await splitter.splitText(data.text);

// 3.Divide into embeddings (convert into co-ordinates)
// const docs = await Promise.all(
//   chunks.map(async (chunk) => {
//     const embedding = await embeddings.embedQuery(chunk);
//     return {
//       text: chunk,
//       embedding,
//     };
//   }),
// );

// const result = await index.upsert({
//   records: docs.map((docs, id) => ({
//     id: `doc-${id}`,
//     values: docs.embedding,
//     metadata: {
//       text: docs.text,
//     },
//   })),
// });

const queryEmbedding = await embeddings.embedQuery("how was the internship experience ?")

console.log(queryEmbedding)

const result = await index.query({
    vector : queryEmbedding,
    topK : 2,
    includeMetadata : true
})

console.log(JSON.stringify(result))
