package villagerrl;

import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;

import net.fabricmc.fabric.api.gametest.v1.GameTest;
import net.minecraft.core.BlockPos;
import net.minecraft.gametest.framework.GameTestHelper;
import net.minecraft.world.Difficulty;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.EntityType;
import net.minecraft.world.entity.ai.memory.MemoryModuleType;
import net.minecraft.world.entity.monster.zombie.Husk;
import net.minecraft.world.entity.npc.villager.Villager;
import net.minecraft.world.entity.schedule.Activity;
import net.minecraft.world.level.block.Blocks;

/** Jalan otomatis di server Minecraft beneran: gradlew runGameTest. */
public class VillagerRLTest {
  /** ONNX di dalam game harus milih aksi yang sama dengan model di Python, di semua 192 kondisi. */
  @GameTest
  public void onnxSamaDenganPython(GameTestHelper test) throws IOException {
    try (InputStream file = VillagerRLTest.class.getResourceAsStream("/keputusan.csv")) {
      String[] rows = new String(file.readAllBytes(), StandardCharsets.UTF_8).trim().split("\n");
      test.assertValueEqual(192, rows.length, "jumlah kondisi");
      for (String row : rows) {
        String[] x = row.split(",");
        float[] obs = {Integer.parseInt(x[0]) / 24f, Float.parseFloat(x[1]), Float.parseFloat(x[2]), Float.parseFloat(x[3])};
        test.assertValueEqual(x[4].equals("0"), VillagerRL.work(obs), "WORK di kondisi " + row);
      }
    }
    test.succeed();
  }

  /** Satu villager petani sehari penuh. Jam-jamnya dipilih yang jadwal bawaannya beda dari policy. */
  @GameTest(maxTicks = 1200)
  public void villagerIkutPolicy(GameTestHelper test) {
    for (BlockPos p : BlockPos.betweenClosed(0, 0, 0, 7, 0, 7)) {
      test.setBlock(p, Blocks.STONE);
    }
    test.setBlock(2, 1, 2, Blocks.COMPOSTER);
    Villager villager = test.spawn(EntityType.VILLAGER, 4, 1, 4);
    Husk[] husk = new Husk[1];
    test.getLevel().setDayTime(8_000);
    test.startSequence()
        .thenWaitUntil(() -> test.assertTrue(villager.getBrain().hasMemoryValue(MemoryModuleType.JOB_SITE), "belum dapat kerjaan"))
        .thenExecute(() -> test.getLevel().setDayTime(500))   // jadwal bawaan: jalan-jalan
        .thenExecuteAfter(40, () -> check(test, villager, Activity.WORK, "WORK (hour 0)"))
        .thenExecute(() -> test.getLevel().setDayTime(10_500))   // jadwal bawaan: kumpul di lonceng
        .thenExecuteAfter(40, () -> check(test, villager, Activity.WORK, "WORK (hour 10)"))
        .thenExecute(() -> test.getLevel().setDayTime(14_500))
        .thenExecuteAfter(40, () -> check(test, villager, Activity.REST, "HIDE (hour 14)"))
        .thenExecute(() -> test.getLevel().setDayTime(20_500))   // jadwal bawaan: tidur
        .thenExecuteAfter(40, () -> check(test, villager, Activity.WORK, "WORK (hour 20)"))
        // Husk di tengah, jadi di pojok mana pun villager masih dalam radius deteksi bawaan (8 blok): panik, dan
        // keputusan jam berikutnya HIDE.
        .thenExecute(() -> husk[0] = test.spawnWithNoFreeWill(EntityType.HUSK, 4, 1, 4))
        .thenExecuteAfter(40, () -> test.getLevel().setDayTime(8_500))
        .thenExecuteAfter(40, () -> check(test, villager, Activity.PANIC, "HIDE (hour 8, enemy)"))
        // Musuhnya hilang: habis panik ikut keputusan jam itu, bukan jadwal bawaan yang nyuruh kerja.
        .thenExecute(() -> husk[0].discard())
        .thenExecuteAfter(200, () -> check(test, villager, Activity.REST, "HIDE (hour 8, enemy)"))
        // Health di bawah 75%: sembunyi, padahal jamnya kerja.
        .thenExecute(() -> {
          villager.setHealth(10);
          test.getLevel().setDayTime(5_500);
        })
        .thenExecuteAfter(40, () -> check(test, villager, Activity.REST, "HIDE (hour 5, hurt)"))
        // Dimatikan: balik ke jadwal bawaan dan namanya hilang.
        .thenExecute(() -> test.getLevel().getGameRules().set(VillagerRL.ON, false, test.getLevel().getServer()))
        .thenExecuteAfter(40, () -> check(test, villager, Activity.WORK, ""))
        .thenExecute(() -> test.getLevel().getGameRules().set(VillagerRL.ON, true, test.getLevel().getServer()))
        // Digigit zombi sampai jadi zombi (di hard pasti): labelnya nggak boleh ikut.
        .thenExecuteAfter(40, () -> {
          check(test, villager, Activity.REST, "HIDE (hour 5, hurt)");
          test.getLevel().getServer().setDifficulty(Difficulty.HARD, true);
          villager.hurtServer(test.getLevel(), test.getLevel().damageSources().mobAttack(test.spawnWithNoFreeWill(EntityType.ZOMBIE, 4, 1, 4)), 100);
          test.assertEntityPresent(EntityType.ZOMBIE_VILLAGER);
          test.assertTrue(test.getEntities(EntityType.ZOMBIE_VILLAGER).stream().noneMatch(Entity::hasCustomName), "labelnya ikut ke zombi");
        })
        .thenSucceed();
  }

  private static void check(GameTestHelper test, Villager villager, Activity activity, String label) {
    test.assertValueEqual(label, villager.getCustomName() == null ? "" : villager.getCustomName().getString(), "nama");
    test.assertValueEqual(activity, villager.getBrain().getActiveNonCoreActivity().orElse(null), "activity waktu " + label);
  }
}
