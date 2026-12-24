package villagerrl;

import java.io.IOException;
import java.io.InputStream;
import java.util.Map;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;
import net.fabricmc.api.ModInitializer;
import net.fabricmc.fabric.api.gamerule.v1.GameRuleBuilder;
import net.minecraft.resources.Identifier;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.entity.ai.memory.MemoryModuleType;
import net.minecraft.world.entity.npc.villager.Villager;
import net.minecraft.world.entity.schedule.Activity;
import net.minecraft.world.level.gamerules.GameRule;
import net.minecraft.world.level.gamerules.GameRuleCategory;

/**
 * Policy hasil training (policy.onnx, dibuat ekspor.py) menggantikan jadwal harian villager yang punya job site.
 *
 * Tiap jam di dalam game (1.000 tick) keadaan villager disusun persis seperti observasi di villager.py, lalu policy
 * memilih WORK atau HIDE. Sisanya tetap bawaan game: jalan ke tujuan, lari dari musuh (PANIC), dan reaksi waktu raid.
 */
public class VillagerRL implements ModInitializer {
  /** /gamerule villagerrl:enabled false = balik ke jadwal bawaan, buat pembanding. */
  public static final GameRule<Boolean> ON = GameRuleBuilder.forBoolean(true).category(GameRuleCategory.MOBS)
      .buildAndRegister(Identifier.fromNamespaceAndPath("villagerrl", "enabled"));

  private static final OrtEnvironment ORT = OrtEnvironment.getEnvironment();
  private static OrtSession policy;

  /** Pengambil keputusan, true = WORK. Bawaannya policy.onnx; diganti cuma waktu eksperimen (Ukur.java). */
  public static java.util.function.BiPredicate<Villager, float[]> decide = (villager, obs) -> work(obs);

  /** Ditempel ke Brain lewat mixin: activity pilihan policy, atau null kalau ikut jadwal bawaan. */
  public interface Schedule {
    void villagerrl$set(Activity choice);
  }

  @Override
  public void onInitialize() {
    try (InputStream file = VillagerRL.class.getResourceAsStream("policy.onnx")) {
      policy = ORT.createSession(file.readAllBytes());
    } catch (IOException | OrtException e) {
      throw new IllegalStateException("policy.onnx nggak bisa dibuka", e);
    }
  }

  public static int hour(ServerLevel level) {
    return (int) (level.getDayTime() % 24000 / 1000);
  }

  /** Sama dengan observasi skenario lanjutan di villager.py: [jam/24, musuh, health, raid]. */
  public static float[] observe(ServerLevel level, Villager villager) {
    boolean enemy = villager.getBrain().hasMemoryValue(MemoryModuleType.NEAREST_HOSTILE);
    // Di simulasi health cuma 1 atau 0,5, jadi dibulatkan ke yang paling dekat.
    float health = villager.getHealth() < 0.75f * villager.getMaxHealth() ? 0.5f : 1;
    return new float[] {hour(level) / 24f, enemy ? 1 : 0, health, level.isRaided(villager.blockPosition()) ? 1 : 0};
  }

  /** true = WORK, false = HIDE. */
  public static boolean work(float[] obs) {
    try (OnnxTensor input = OnnxTensor.createTensor(ORT, new float[][] {obs});
        OrtSession.Result output = policy.run(Map.of("obs", input))) {
      return ((long[]) output.get(0).getValue())[0] == 0;
    } catch (OrtException e) {
      throw new IllegalStateException("policy.onnx gagal dijalankan", e);
    }
  }
}
