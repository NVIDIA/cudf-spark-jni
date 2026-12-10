/*
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

import org.apache.spark.sql.functions._

val path = java.nio.file.Files.createTempDirectory("parquet-unicode-footer").toUri.toString
val sigma = "\u039F\u0394\u039F\u03A3"
val dottedI = "\u0130D"
val unselected = "\u540D\u5B57"

spark.conf.set("spark.cudf.sql.enabled", "false")
spark.conf.set("spark.sql.caseSensitive", "false")
val fillers = (0 until 12).map(i => lit(i).as(s"c$i"))
val columns = fillers ++ Seq(col("id").as(sigma), col("id").as(dottedI), col("id").as(unselected))
spark.range(3).select(columns: _*).write.mode("overwrite").parquet(path)

spark.conf.set("spark.cudf.sql.format.parquet.reader.footer.type", "NATIVE")
for (gpu <- Seq(false, true); columns <- Seq(Seq("c1"), Seq(sigma, dottedI))) {
  spark.conf.set("spark.cudf.sql.enabled", gpu.toString)
  val projection = if (columns.size == 1) "ASCII" else "Unicode"
  try {
    val rows = spark.read.parquet(path).select(columns.map(c => col(c)): _*).collect()
    println(s"gpu=$gpu projection=$projection rows=" + rows.map(_.toString).sorted.mkString(","))
  } catch {
    case e: Exception =>
      val causes = Iterator.iterate[Throwable](e)(_.getCause).takeWhile(_ != null)
      val summary = causes.map(_.toString.take(200)).mkString(" | ")
      println(s"gpu=$gpu projection=$projection failed=$summary")
  }
}
System.exit(0)
